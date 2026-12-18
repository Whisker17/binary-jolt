//! The folded `memory.bytecode` producer over `cuda/device/bytecode.cu`: the
//! address phase of bytecode read checking. Round 0 scatters the four cycle
//! weight tables over the trace's bytecode rows, every round reads its bound
//! challenge from the schedule's own draw slot, and the output step folds the
//! static columns and writes all [`OUTPUTS`] claims to its destination.
//!
//! The device runs [`BytecodePlan::lowered`], which absorbs the claims as one
//! public message where the recorder's schedule absorbs one field per message.
//! The two schedules leave the same transcript, so [`replay_bytecode`] replays
//! a device run against the recorder's schedule.
//!
//! Round `j >= 1` binds the previous variable while it sums, writing bank `a`
//! when `j` is odd and `b` when it is even, so no round writes a table of the
//! full address domain.

pub(crate) const NATIVE_COLUMNS: usize = 12;
mod host;
mod host_public;
pub(crate) mod hosted;
mod job;
pub mod pair;
pub mod projection;
use host::{BytecodeInputs, Scalars};
use host_public::{launch_public, PublicArgs};
use job::STATIC_ROWS_ROLE;
pub use job::{BytecodeJob, BytecodeLayout, DeviceBytecode};

use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::HostedRecorder;
use binary_jolt_transcript::schedule::{
    extract, replay, BatchClaim, Channel, ClaimChannels, Error, ExtractionTranscript, Failure,
    FieldSource, Mismatch, Op, ReducedClaim, RoundEncoding, RoundForm, Run, Schedule, ValueRange,
    Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::proof::{BatchProof, BytecodeAddressValues, StaticColumns};
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddressOutputClaims, MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims,
    MemoryBytecodeBatchOutputClaims, MemoryBytecodeBatchOutputPoints, MemoryBytecodeBatchSumchecks,
};
use jolt_field::{One, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{round_pow_bits, CompressedSumcheckProof};
use jolt_transcript::ProverState;

use super::outer::{disjoint, Region, Slots, Table};
use super::ScheduleError;
use crate::device::ffi::{cuda_memset_async, Handle, Status, SUCCESS};
use crate::device::{Shape, StaticInput, TableId};

/// Output claims: the address claim, then the static bytecode columns.
pub const OUTPUTS: usize = 1 + SHEET_COLUMNS;
/// Dense products: `H_router R_router`, `H_read R_read`, `H_val R_val`, `H_pc R_pc`.
pub const PAIRS: usize = 4;
/// Columns a round reads and binds: the four `H`, the four `R`, then `Valid`.
pub const COLUMNS: usize = 2 * PAIRS + 1;
/// Address variables a plan accepts; the launch arguments hold this many draws.
pub const MAX_ROUNDS: usize = 32;
/// Block partials a round may write, as in `cuda/device/bytecode.cu`.
pub const ROUND_BLOCKS: usize = 1024;
/// Blocks that fold the static columns, as in `cuda/device/bytecode.cu`.
pub const COLUMN_BLOCKS: usize = 64;
/// Scratch fields: round partials, the block counter, then column partials.
pub const SCRATCH_FIELDS: usize = 3 * ROUND_BLOCKS + 1 + SHEET_COLUMNS * COLUMN_BLOCKS;
/// Fields of the public table: `H_router`, `H_read`, `H_val`, `H_pc`, `Valid`.
pub const PUBLIC_COLUMNS: usize = PAIRS + 1;
/// Scatter threads a trace fills before each thread takes more than 16 cycles.
const SCATTER_THREAD_BITS: usize = 19;
/// The scatter's shortest per-thread run of cycles, as a power of two.
const MIN_CHUNK_BITS: usize = 4;
pub(crate) const DEGREE: u8 = 2;
const THREADS: usize = 256;

const ROUND_PARTIALS: usize = 0;
const COUNTER: usize = 3 * ROUND_BLOCKS;
const COLUMN_PARTIALS: usize = COUNTER + 1;
const INDEX_ROLE: usize = 4;
const _: () = assert!(COLUMN_PARTIALS + SHEET_COLUMNS * COLUMN_BLOCKS == SCRATCH_FIELDS);

/// The trace and address geometry of one run, with the scatter's split of each
/// cycle into an equality-table index pair. Only [`Geometry::new`] builds one,
/// so every geometry has bounded dimensions and `chunk_bits <= lo_bits <= log_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    log_t: usize,
    log_k: usize,
    lo_bits: usize,
    chunk_bits: usize,
}

impl Geometry {
    /// Refuses a trace of one cycle or more than `2^40`, and an address domain
    /// whose row indices need 32 bits, which the scatter reserves for no row.
    pub fn new(log_t: usize, log_k: usize) -> Option<Self> {
        let valid = (1..=40).contains(&log_t) && (1..MAX_ROUNDS).contains(&log_k);
        let chunk_bits = log_t
            .saturating_sub(SCATTER_THREAD_BITS)
            .max(MIN_CHUNK_BITS.min(log_t));
        let lo_bits = log_t.div_ceil(2).max(chunk_bits);
        valid.then_some(Self {
            log_t,
            log_k,
            lo_bits,
            chunk_bits,
        })
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    pub fn log_k(&self) -> usize {
        self.log_k
    }

    /// Cycle bits of the low equality half. A scatter thread's cycles share one
    /// high index, so its run multiplies by the high factor once.
    pub fn lo_bits(&self) -> usize {
        self.lo_bits
    }

    /// Each scatter thread takes `2^chunk_bits` consecutive cycles.
    pub fn chunk_bits(&self) -> usize {
        self.chunk_bits
    }

    pub fn cycles(&self) -> usize {
        1 << self.log_t
    }

    pub fn rows(&self) -> usize {
        1 << self.log_k
    }

    /// Fields of the equality table: `eq(r_3)`, `eq(r_4)`, `eq(r_5)` low halves,
    /// then their high halves.
    pub fn eq_fields(&self) -> usize {
        3 * ((1 << self.lo_bits) + (1 << (self.log_t - self.lo_bits)))
    }

    /// Fields of the cycle row indices, four 32-bit indices per field.
    pub fn index_fields(&self) -> usize {
        self.cycles().div_ceil(4)
    }

    /// Per-column fields of banks `a` and `b`: round 1 writes `a` at half the
    /// rows and round 2 writes `b` at a quarter.
    pub fn bank_strides(&self) -> [usize; 2] {
        [(self.rows() / 2).max(1), (self.rows() / 4).max(1)]
    }

    /// Fields of each table in [`BytecodeRegions`] order.
    pub fn fields(&self) -> [usize; 8] {
        let [a, b] = self.bank_strides();
        let rows = self.rows();
        [
            PUBLIC_COLUMNS * rows,
            PAIRS * rows,
            COLUMNS * a,
            COLUMNS * b,
            self.index_fields(),
            self.eq_fields(),
            2 * rows,
            SCRATCH_FIELDS,
        ]
    }

    /// Device bytes of every table, which are all live together.
    pub fn bytes(&self) -> usize {
        self.fields().iter().sum::<usize>() * size_of::<F128>()
    }

    /// Declares the tables live over `live`, in [`BytecodeRegions`] order.
    pub(crate) fn declare(
        &self,
        shape: &mut Shape,
        live: RangeInclusive<u32>,
        resident: bool,
    ) -> Result<[Option<TableId<F128>>; 8], ScheduleError> {
        let fields = self.fields();
        let ids = std::array::from_fn(|role| {
            if resident && role == STATIC_ROWS_ROLE {
                return shape
                    .static_input(StaticInput::Bytecode, fields[role], live.clone())
                    .map(Some);
            }
            (role != INDEX_ROLE || !resident)
                .then(|| shape.table(fields[role], live.clone()))
                .transpose()
        });
        let [a, b, c, d, e, f, g, h] = ids;
        Ok([a?, b?, c?, d?, e?, f?, g?, h?])
    }
}

/// `BytecodeScatterArgs` in `cuda/device/bytecode.cu`.
#[repr(C)]
pub(crate) struct ScatterArgs {
    indices: *const c_void,
    eq: *const c_void,
    weights: *const c_void,
    counter: *const c_void,
    cycles: u64,
    rows: u64,
    lo_bits: u32,
    chunk_bits: u32,
}

/// `BytecodeRoundArgs` in `cuda/device/bytecode.cu`.
#[repr(C)]
pub(crate) struct RoundArgs {
    source: [*const c_void; COLUMNS],
    target: [*const c_void; COLUMNS],
    bound: [*const c_void; MAX_ROUNDS],
    coefficient: *const c_void,
    out: *const c_void,
    partials: *const c_void,
    counter: *const c_void,
    indices: *const c_void,
    pairs: u64,
    final_index: u64,
    kappa: [u64; 2],
    next: [u64; 2],
    entry: [u64; 2],
    round: u32,
    raw: u32,
    blocks: u32,
    reserved: u32,
}

/// `BytecodeTerminalArgs` in `cuda/device/bytecode.cu`.
#[repr(C)]
pub(crate) struct TerminalArgs {
    source: [*const c_void; 2 * PAIRS],
    bound: [*const c_void; MAX_ROUNDS],
    rows: *const c_void,
    partials: *const c_void,
    counter: *const c_void,
    outputs: *const c_void,
    indices: *const c_void,
    row_count: u64,
    next: [u64; 2],
    entry: [u64; 2],
    rounds: u32,
    raw: u32,
    blocks: u32,
    reserved: u32,
}

const _: () = assert!(size_of::<ScatterArgs>() == 6 * 8 + 2 * 4);
const _: () = assert!(size_of::<RoundArgs>() == (2 * COLUMNS + MAX_ROUNDS + 5) * 8 + 8 * 8 + 4 * 4);
const _: () =
    assert!(size_of::<TerminalArgs>() == (2 * PAIRS + MAX_ROUNDS + 5) * 8 + 5 * 8 + 4 * 4);

/// What the folded producer does at one op of [`BytecodePlan::lowered`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BytecodeStep {
    /// Round `round`, which first binds the previous variable with draw `round`.
    Round { round: usize },
    /// All [`OUTPUTS`] claims `[address_claim, columns..]` at slots from `slot`,
    /// at the point of draws `1..=log_k`.
    Output { slot: u32 },
}

/// The `memory.bytecode` schedule the recorder emits over `log_k` address
/// variables, and the schedule the device runs in its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodePlan {
    log_k: usize,
    canonical: Schedule,
    lowered: Schedule,
    steps: Vec<(usize, BytecodeStep)>,
}

impl BytecodePlan {
    /// Checks that `schedule` is exactly the recorder's one-member batch over
    /// `log_k` address variables: the slot counts and batch claim, the private
    /// input absorb, the coefficient squeeze, each private degree-2 round with
    /// its grind and challenge slot, then one public computed absorb per output
    /// claim. Any other op, an extra op or another slot fails at its index.
    pub fn new(schedule: &Schedule, log_k: usize) -> Result<Self, ScheduleError> {
        let end = schedule.ops().len();
        if !(1..MAX_ROUNDS).contains(&log_k) {
            return Err(ScheduleError::at(end, Failure::TableShape));
        }
        let canonical = batch_schedule(log_k, 1)?;
        if *schedule != canonical {
            let ops = schedule.ops().iter().zip(canonical.ops());
            let index = ops.take_while(|(a, b)| a == b).count();
            return Err(ScheduleError::at(index, Failure::TableShape));
        }
        let rounds = (0..log_k).map(|round| (2 + 3 * round, BytecodeStep::Round { round }));
        let slot = log_k as u32 + 2;
        let steps = rounds.chain([(2 + 3 * log_k, BytecodeStep::Output { slot })]);
        Ok(Self {
            log_k,
            lowered: batch_schedule(log_k, OUTPUTS as u32)?,
            canonical,
            steps: steps.collect(),
        })
    }

    /// The folded step at op `index` of [`Self::lowered`], provided that op is
    /// `op`. The caller binds the whole lowered schedule before any step.
    pub(crate) fn step_for(&self, index: usize, op: Op) -> Result<BytecodeStep, Failure> {
        let at = (self.steps)
            .binary_search_by_key(&index, |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        let planned = self.lowered.ops().get(index) == Some(&op);
        planned
            .then_some(self.steps[at].1)
            .ok_or(Failure::TableShape)
    }

    /// Refuses any schedule but [`Self::lowered`], failing at the first op
    /// that differs, so a changed prelude or an extra op never reaches a step.
    pub(crate) fn bind(&self, schedule: &Schedule) -> Result<(), ScheduleError> {
        let ops = schedule.ops().iter().zip(self.lowered.ops());
        let index = ops.take_while(|(a, b)| a == b).count();
        (*schedule == self.lowered)
            .then_some(())
            .ok_or(ScheduleError::at(index, Failure::TableShape))
    }

    /// Each op of [`Self::lowered`] that runs a folded step, in op order.
    pub fn steps(&self) -> &[(usize, BytecodeStep)] {
        &self.steps
    }

    pub fn log_k(&self) -> usize {
        self.log_k
    }

    /// The recorder's schedule, which absorbs each output claim on its own.
    pub fn canonical(&self) -> &Schedule {
        &self.canonical
    }

    /// The device schedule: [`Self::canonical`] with its output absorbs
    /// coalesced into one message over the same slots.
    pub fn lowered(&self) -> &Schedule {
        &self.lowered
    }
}

/// The one-member batch over `log_k` rounds whose output claims the transcript
/// absorbs `per_absorb` fields at a time.
fn batch_schedule(log_k: usize, per_absorb: u32) -> Result<Schedule, ScheduleError> {
    batch_schedule_with_outputs(
        std::iter::repeat_n(usize::from(DEGREE), log_k),
        1,
        OUTPUTS as u32,
        per_absorb,
    )
}

fn batch_schedule_with_outputs(
    degrees: impl ExactSizeIterator<Item = usize>,
    inputs: u32,
    outputs: u32,
    per_absorb: u32,
) -> Result<Schedule, ScheduleError> {
    let failed = |error: Error| ScheduleError::at(error.op_index, error.kind);
    let one = |start| ValueRange { start, len: 1 };
    let rounds = degrees.len() as u32;
    let head = 2 * inputs;
    let mut builder = Schedule::builder(rounds + head + outputs, 0, rounds);
    let absorb = |channel, start, len, source| Op::Absorb {
        channel,
        values: ValueRange { start, len },
        source,
    };
    for input in 0..inputs {
        builder
            .push(absorb(Channel::Private, input, 1, FieldSource::Slots))
            .map_err(failed)?;
    }
    for coefficient in inputs..head {
        builder
            .push(Op::Squeeze {
                into: one(coefficient),
            })
            .map_err(failed)?;
    }
    for (round, degree) in (0..rounds).zip(degrees) {
        let bits = round_pow_bits::<F128, ExtractionTranscript>(degree)
            .map_err(|_| ScheduleError::at(round as usize, Failure::Difficulty))?;
        let form = RoundForm::Plain { degree };
        let encoding = RoundEncoding::Private;
        for op in [
            Op::AbsorbRound {
                round,
                form,
                encoding,
            },
            Op::Grind { bits, nonce: round },
            Op::Squeeze {
                into: one(head + round),
            },
        ] {
            builder.push(op).map_err(failed)?;
        }
    }
    for k in (0..outputs).step_by(per_absorb as usize) {
        let len = per_absorb.min(outputs - k);
        builder
            .push(absorb(
                Channel::Public,
                rounds + head + k,
                len,
                FieldSource::Computed,
            ))
            .map_err(failed)?;
    }
    let claim = BatchClaim {
        inputs: ValueRange {
            start: 0,
            len: inputs,
        },
        coefficients: ValueRange {
            start: inputs,
            len: inputs,
        },
    };
    builder.build(Some(claim)).map_err(failed)
}

/// The schedule of batch `memory.bytecode` as the CPU prover absorbs it, and
/// the values it starts from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeSchedule {
    pub schedule: Schedule,
    /// The member's input claim, which the schedule absorbs first.
    pub input_claim: F128,
}

impl BytecodeSchedule {
    /// Extracts the schedule from the batch's own prelude. The schedule does not
    /// depend on `claims`, which only set [`Self::input_claim`].
    pub fn new(
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        claims: &MemoryBytecodeBatchInputClaims<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
    ) -> Result<Self, ScheduleError> {
        let channels = ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        };
        let degrees = batch
            .degree_schedule()
            .map_err(|_| ScheduleError::at(0, Failure::TableShape))?;
        let recorder = HostedRecorder::new(ClaimRecorder::default(), Vec::new());
        let mut input_claim = None;
        let schedule = extract(
            recorder,
            channels,
            &degrees,
            &[F128::one(); OUTPUTS],
            |rec, tape| {
                batch
                    .begin_batch(claims, challenges, rec, tape)
                    .map(|(head, _)| {
                        input_claim = head.members.first().map(|member| member.input_claim);
                        head
                    })
            },
        )
        .map_err(|error| ScheduleError::at(error.op_index, error.kind))?;
        let input_claim = input_claim.ok_or(ScheduleError::at(0, Failure::TableShape))?;
        Ok(Self {
            schedule,
            input_claim,
        })
    }

    /// The schedule's values: the input claim in the batch claim's slot.
    pub fn values(&self) -> Option<Values> {
        let mut fields = vec![None; self.schedule.slot_counts().0 as usize];
        let inputs = self.schedule.batch_claim()?.inputs;
        *fields.get_mut(inputs.start as usize)? = Some(self.input_claim);
        let mut values = Values::new(fields, Vec::new());
        values.mark_derived(inputs).ok()?;
        Some(values)
    }
}

/// The tables of a folded run, in [`Geometry::fields`] order. The run writes
/// `weights`, the banks and the scratch, so those must not be read-only.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BytecodeRegions<T = Region> {
    /// `H_router`, `H_read`, `H_val`, `H_pc`, then `Valid`, `2^log_k` each.
    pub(crate) public: T,
    /// The four scattered `R` tables in AoS `F128[rows][4]` layout, cleared and filled in round 0.
    pub(crate) weights: T,
    /// Bank `a`, [`COLUMNS`] columns at the first of [`Geometry::bank_strides`].
    pub(crate) a: T,
    /// Bank `b`, [`COLUMNS`] columns at the second of [`Geometry::bank_strides`].
    pub(crate) b: T,
    pub(crate) indices: T,
    pub(crate) eq: T,
    pub(crate) rows: T,
    /// [`SCRATCH_FIELDS`] fields this run owns.
    pub(crate) scratch: T,
}

impl<T> BytecodeRegions<T> {
    fn from_array([public, weights, a, b, indices, eq, rows, scratch]: [T; 8]) -> Self {
        Self {
            public,
            weights,
            a,
            b,
            indices,
            eq,
            rows,
            scratch,
        }
    }

    fn each_ref(&self) -> [&T; 8] {
        [
            &self.public,
            &self.weights,
            &self.a,
            &self.b,
            &self.indices,
            &self.eq,
            &self.rows,
            &self.scratch,
        ]
    }

    fn into_array(self) -> [T; 8] {
        [
            self.public,
            self.weights,
            self.a,
            self.b,
            self.indices,
            self.eq,
            self.rows,
            self.scratch,
        ]
    }
}

/// A table with the job and role it was staged for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tagged<T> {
    table: T,
    job: u64,
    role: usize,
}

impl<T: Table> BytecodeRegions<T> {
    /// Whether each table holds exactly its [`Geometry::fields`] and the tables
    /// the launches write allow it.
    fn fit(&self, geometry: &Geometry) -> bool {
        let tables = self.into_array().into_iter().zip(geometry.fields());
        let sized = tables.clone().all(|(t, n)| t.region().fields == n);
        let written = [self.weights, self.a, self.b, self.scratch];
        sized && written.iter().all(|t| !t.region().read_only)
    }
}

/// Field `index` of a leased table.
fn field(base: *const c_void, index: usize) -> *const c_void {
    base.wrapping_byte_add(index * size_of::<F128>())
}

fn limbs(value: F128) -> [u64; 2] {
    let raw = value.to_raw();
    [raw as u64, (raw >> 64) as u64]
}

/// One launch of a folded step.
#[derive(Clone, Copy)]
pub(crate) enum Launch<'a> {
    /// Zeroes `fields` fields at `at`.
    Clear {
        at: *const c_void,
        fields: usize,
    },
    Public(&'a PublicArgs),
    Scatter(&'a ScatterArgs),
    Round(&'a RoundArgs),
    Terminal(&'a TerminalArgs),
}

/// The only device calls a folded step makes: stream-ordered launches and
/// memsets. None waits.
pub(crate) trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// launch reads or writes, and stays so until it completes.
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status;
}

/// The CUDA launchers of `cuda/device/bytecode.cu` and the runtime's memset.
struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        let bytes = |fields: usize| fields * size_of::<F128>();
        // SAFETY: forwarded from this function's contract; each launcher copies
        // its arguments by value.
        unsafe {
            match launch {
                Launch::Clear { at, fields } => {
                    cuda_memset_async(at.cast_mut(), 0, bytes(fields), stream)
                }
                Launch::Public(args) => launch_public(args, stream),
                Launch::Scatter(args) => kernels::scatter(args, stream),
                Launch::Round(args) => kernels::round(args, stream),
                Launch::Terminal(args) => kernels::terminal(args, stream),
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod kernels {
    use super::{RoundArgs, ScatterArgs, TerminalArgs};
    use crate::device::ffi::{Handle, Status};
    use crate::device::telemetry;

    mod raw {
        use super::{Handle, RoundArgs, ScatterArgs, Status, TerminalArgs};

        extern "C" {
            pub(super) fn bjg_bytecode_scatter(args: *const ScatterArgs, stream: Handle) -> Status;
            pub(super) fn bjg_bytecode_round(args: *const RoundArgs, stream: Handle) -> Status;
            pub(super) fn bjg_bytecode_terminal(
                args: *const TerminalArgs,
                stream: Handle,
            ) -> Status;
        }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn scatter(args: &ScatterArgs, stream: Handle) -> Status {
        telemetry::called("bjg_bytecode_scatter");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_bytecode_scatter(args, stream) }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn round(args: &RoundArgs, stream: Handle) -> Status {
        telemetry::called("bjg_bytecode_round");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_bytecode_round(args, stream) }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn terminal(args: &TerminalArgs, stream: Handle) -> Status {
        telemetry::called("bjg_bytecode_terminal");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_bytecode_terminal(args, stream) }
    }
}

/// Without feature `cuda` every launcher reports `cudaErrorNoDevice`, as the
/// runtime calls in `ffi` do.
#[cfg(not(feature = "cuda"))]
mod kernels {
    use super::{RoundArgs, ScatterArgs, TerminalArgs};
    use crate::device::ffi::{Handle, Status, ERROR_NO_DEVICE};

    pub(super) unsafe fn scatter(_: &ScatterArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn round(_: &RoundArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn terminal(_: &TerminalArgs, _: Handle) -> Status {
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

/// The checked launches of one job over tables staged for it.
struct BytecodeCore<'a, T> {
    job: &'a BytecodeJob,
    tables: BytecodeRegions<T>,
    compact_rows: Option<T>,
}

impl<'a, T: Table> BytecodeCore<'a, T> {
    /// Refuses a `schedule` other than the job's lowered schedule, a table
    /// staged for another job or role, tables of other lengths, read-only
    /// written tables and any two overlapping regions.
    fn new(
        job: &'a BytecodeJob,
        tables: BytecodeRegions<Tagged<T>>,
        schedule: &Schedule,
    ) -> Result<Self, ScheduleError> {
        job.plan().bind(schedule)?;
        let tagged = tables.into_array();
        let own = (tagged.iter().enumerate()).all(|(role, t)| (t.job, t.role) == (job.id(), role));
        let tables = BytecodeRegions::from_array(tagged.map(|t| t.table));
        let valid = own
            && job.scalars().final_index < job.geometry().rows()
            && tables.fit(&job.geometry())
            && (job.compact_public().is_none() || !tables.public.region().read_only)
            && disjoint(tables.into_array().map(Table::region));
        valid
            .then_some(Self {
                job,
                tables,
                compact_rows: None,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Matches the step's op against the plan, then enqueues its launches.
    fn enqueue(&self, step: &impl Slots<T>, kernels: &impl Kernels) -> Result<(i32, u8), Failure> {
        match self.job.plan().step_for(step.index(), step.op())? {
            BytecodeStep::Round { round } => self.round(step, kernels, round),
            BytecodeStep::Output { .. } => self.output(step, kernels),
        }
    }

    /// The nine columns that round `round` reads: the public and scattered
    /// tables through round 1, then the bank its predecessor wrote.
    fn source(
        &self,
        step: &impl Slots<T>,
        round: usize,
    ) -> Result<[*const c_void; COLUMNS], Failure> {
        if round <= 1 {
            let (public, weights) = (
                step.input(self.tables.public)?,
                step.input(self.tables.weights)?,
            );
            let rows = self.job.geometry().rows();
            return Ok(std::array::from_fn(|c| match c {
                0..PAIRS => field(public, c * rows),
                PAIRS..8 => field(weights, c - PAIRS),
                _ => field(public, PAIRS * rows),
            }));
        }
        self.bank(step, round - 1)
    }

    /// The columns of the bank round `round >= 1` writes.
    fn bank(
        &self,
        step: &impl Slots<T>,
        round: usize,
    ) -> Result<[*const c_void; COLUMNS], Failure> {
        let [a, b] = self.job.geometry().bank_strides();
        let (table, stride) = if round % 2 == 1 {
            (self.tables.a, a)
        } else {
            (self.tables.b, b)
        };
        let base = step.input(table)?;
        Ok(std::array::from_fn(|c| field(base, c * stride)))
    }

    /// Draws `1..=count` as device addresses, null past `count`.
    fn bound(step: &impl Slots<T>, count: usize) -> Result<[*const c_void; MAX_ROUNDS], Failure> {
        let mut bound = [ptr::null(); MAX_ROUNDS];
        for (k, pointer) in bound.iter_mut().take(count).enumerate() {
            *pointer = step.draw(k + 1)?;
        }
        Ok(bound)
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        round: usize,
    ) -> Result<(i32, u8), Failure> {
        let (tables, scalars) = (&self.tables, self.job.scalars());
        let geometry = &self.job.geometry();
        let scratch = step.input(tables.scratch)?;
        let indices = step.input(tables.indices)?;
        let pairs = geometry.rows() >> (round + 1);
        let blocks = pairs.div_ceil(THREADS).min(ROUND_BLOCKS);
        let target = match round {
            0 => [ptr::null(); COLUMNS],
            _ => self.bank(step, round)?,
        };
        let args = RoundArgs {
            source: self.source(step, round)?,
            target,
            bound: Self::bound(step, round)?,
            coefficient: step.draw(0)?,
            out: step.destination().0.cast_const(),
            partials: field(scratch, ROUND_PARTIALS),
            counter: field(scratch, COUNTER),
            indices,
            pairs: pairs as u64,
            final_index: scalars.final_index as u64,
            kappa: limbs(scalars.kappa),
            next: limbs(scalars.next),
            entry: limbs(scalars.entry),
            round: round as u32,
            raw: u32::from(round <= 1),
            blocks: blocks as u32,
            reserved: 0,
        };
        let (_, stream) = step.destination();
        let status = if round == 0 {
            let weights = step.input(tables.weights)?;
            let scatter = ScatterArgs {
                indices,
                eq: step.input(tables.eq)?,
                weights,
                counter: args.counter,
                cycles: geometry.cycles() as u64,
                rows: geometry.rows() as u64,
                lo_bits: geometry.lo_bits as u32,
                chunk_bits: geometry.chunk_bits as u32,
            };
            let clear = Launch::Clear {
                at: weights,
                fields: tables.weights.region().fields,
            };
            let public = self
                .job
                .compact_public()
                .map(|compact| {
                    let packed = step.input(self.compact_rows.ok_or(Failure::TableShape)?)?;
                    let lut = step.input(tables.a)?;
                    let output = step.input(tables.public)?;
                    Ok(compact.args(packed, lut, output, geometry.rows()))
                })
                .transpose()?;
            let init = public.as_ref().map(Launch::Public);
            let launches = [clear, Launch::Scatter(&scatter), Launch::Round(&args)];
            // SAFETY: every address is a leased input or this step's challenge
            // slot or destination, sized and disjoint as `new` checked.
            unsafe {
                let status = launch_all(kernels, stream, init.as_slice());
                if status == SUCCESS {
                    launch_all(kernels, stream, &launches)
                } else {
                    status
                }
            }
        } else {
            // SAFETY: as above.
            unsafe { launch_all(kernels, stream, &[Launch::Round(&args)]) }
        };
        Ok((status, DEGREE))
    }

    /// Folds the static columns and binds the last variable, writing all
    /// [`OUTPUTS`] claims to the coalesced absorb's destination.
    fn output(&self, step: &impl Slots<T>, kernels: &impl Kernels) -> Result<(i32, u8), Failure> {
        let scratch = step.input(self.tables.scratch)?;
        let (outputs, stream) = step.destination();
        let rounds = self.job.plan().log_k();
        let last = rounds - 1;
        let columns = if last == 0 {
            self.source(step, 0)?
        } else {
            self.bank(step, last)?
        };
        let (rows, scalars) = (self.job.geometry().rows(), self.job.scalars());
        let args = TerminalArgs {
            source: std::array::from_fn(|c| columns[c]),
            bound: Self::bound(step, rounds)?,
            rows: step.input(self.tables.rows)?,
            partials: field(scratch, COLUMN_PARTIALS),
            counter: field(scratch, COUNTER),
            outputs: outputs.cast_const(),
            indices: step.input(self.tables.indices)?,
            row_count: rows as u64,
            next: limbs(scalars.next),
            entry: limbs(scalars.entry),
            rounds: rounds as u32,
            raw: u32::from(last == 0),
            blocks: rows.div_ceil(THREADS).min(COLUMN_BLOCKS) as u32,
            reserved: 0,
        };
        // SAFETY: the terminal reads leased tables, writes the scratch's column
        // partials and the `OUTPUTS` fields of the matched op's destination.
        let status = unsafe { launch_all(kernels, stream, &[Launch::Terminal(&args)]) };
        Ok((status, 0))
    }
}

/// The output claim at each computed slot of `plan`, from the receipt's
/// `outputs` in `[address_claim, columns..]` order.
pub(crate) fn output_at(plan: &BytecodePlan, outputs: &[F128], slot: u32) -> Option<F128> {
    plan.steps().iter().find_map(|(_, step)| match *step {
        BytecodeStep::Output { slot: start } => {
            let offset = slot.checked_sub(start)?;
            outputs.get(offset as usize).copied()
        }
        BytecodeStep::Round { .. } => None,
    })
}

/// Replays a folded receipt against the proof on the recorder's schedule
/// [`BytecodePlan::canonical`]: `wire` holds the proof's compressed round
/// coefficients in round order and `outputs` the [`OUTPUTS`] claims. The first
/// receipt entry that disagrees fails at its op.
pub fn replay_bytecode(
    plan: &BytecodePlan,
    transcript: &mut ProverState<LaneKeccak>,
    values: &mut Values,
    run: &Run,
    wire: &[F128],
    outputs: &[F128],
) -> Result<Option<ReducedClaim>, Mismatch> {
    replay(
        plan.canonical(),
        transcript,
        values,
        run,
        wire,
        |slot, _| output_at(plan, outputs, slot).ok_or(Failure::UnsetValue),
    )
}

/// The batch wire, output claims and output points of a run whose round
/// challenges are `point`, from its replay's reduced claim. `committed` keeps
/// the static columns on the wire, as a committed program's proof carries them.
pub fn receipt(
    run: &Run,
    point: &[F128],
    committed: bool,
) -> Option<(
    BatchProof<BytecodeAddressValues>,
    MemoryBytecodeBatchOutputClaims<F128>,
    MemoryBytecodeBatchOutputPoints<F128>,
)> {
    let (values, claims) = receipt_values(&run.records.computed, committed)?;
    let rounds = &run.records.rounds;
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
        },
        values,
    };
    let points = MemoryBytecodeBatchOutputPoints {
        bytecode_read_address: BytecodeReadAddressOutputClaims {
            address_claim: point.to_vec(),
            columns: vec![point.to_vec()],
        },
    };
    Some((proof, claims, points))
}

pub(crate) fn receipt_values(
    outputs: &[F128],
    committed: bool,
) -> Option<(BytecodeAddressValues, MemoryBytecodeBatchOutputClaims<F128>)> {
    let (&address_claim, columns) = outputs.split_first()?;
    (outputs.len() == OUTPUTS).then_some(())?;
    let values = BytecodeAddressValues {
        address_claim,
        columns: committed.then(|| StaticColumns(columns.to_vec())),
    };
    let claims = MemoryBytecodeBatchOutputClaims {
        bytecode_read_address: BytecodeReadAddressOutputClaims {
            address_claim,
            columns: columns.to_vec(),
        },
    };
    Some((values, claims))
}

#[cfg(test)]
mod tests;
