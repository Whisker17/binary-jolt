//! Folded RAM producers for `memory.read` and `memory.value` over
//! `cuda/device/ram.cu`. Every bound challenge is a device read of the
//! schedule's own draw, so a member's rounds enqueue without a host wait and the
//! run reads back only at the batch boundary.
//!
//! Three members share one launch set:
//! - [`output`]: `ram_output_check`, `Σ_k eq(τ, k) M(k) D(k)` over the address
//!   bits, where `M` is the output window and `D` the lifted final word with
//!   the window's I/O words removed.
//! - [`cycle`]: the cycle rounds of `ram_read_checking`, `Σ_j eq(r_cycle, j)
//!   ra(j) Val(j)` at the address point the schedule drew.
//! - [`value`]: the RAM relation of `ram_val_evaluation`.
//!
//! The first two run one two-column Gruen engine ([`PairCore`]). Round 0 decodes
//! its pairs from the source and writes nothing; round 1 decodes, binds and
//! writes bank `a` at half the entries; later rounds read one bank and write the
//! other, so no round writes a full-length column. Each round is one launch: its
//! last block reduces the block sums and writes the round message. Round 0 first
//! clears the reduction counter in the member's scratch.
//!
//! These are standalone producers: [`RamPlan`] accepts a schedule that runs one
//! member alone, and a producer runs only that schedule. The recorder's `memory.read` and `memory.value` batches run
//! several members, with one weighted sum per round and inactive-member
//! padding, which no producer here computes, so [`RamPlan::new`] refuses them.

use std::ffi::{c_int, c_void};
use std::ptr;

pub(crate) mod address;
pub(crate) mod allocation;
pub(crate) mod batch;
pub mod cycle;
#[cfg(feature = "test-utils")]
pub mod host;
pub mod input;
pub mod joint;
pub mod output;
mod plan;
pub mod ports;
pub mod value;

pub use cycle::{CycleTables, FoldedCycle};
pub use input::{InputError, RamInitial, RamRanges, RamTrace};
pub use output::{FoldedOutput, OutputTables};
pub use plan::{Kind, Member, PlannedStep, RamPlan, RamStep};
use ports::History;
pub use value::{value_suffix, FoldedValue, ValueTables};

use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::outer::{disjoint, equality, Slots, Table};
use super::ScheduleError;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::SUCCESS;
use cycle::CycleRegions;
use output::OutputRegions;

/// Threads per block in every RAM kernel.
pub const THREADS: usize = 256;
/// Source entries one decoding block covers: 16 consecutive entries per thread.
pub const CHUNK: usize = 16 * THREADS;
/// Block partials a round may write.
pub const MAX_BLOCKS: usize = 4096;
/// Widest block partial: the value round's five coefficients.
const WIDTH: usize = 5;
/// Scratch fields: block partials, the reduction counter, then [`State`].
pub const SCRATCH_FIELDS: usize = WIDTH * MAX_BLOCKS + 1 + STATE;
const STATE: usize = 5;
/// The running state after the partials and counter: the Gruen scalar, the
/// value round's `LT` and `eq` prefixes, the protection weight and the initial
/// value at the address point.
#[derive(Clone, Copy)]
enum State {
    Pw = 3,
    Base = 4,
}
/// The largest address point a point launch takes.
pub const MAX_POINT_BITS: usize = 32;

/// Fields per column of banks `a` and `b` for `rounds` rounds: round 1 writes
/// `a` at half the entries (round 0 writes all when it is the last), and round 2
/// writes `b` at a quarter. The terminal reads two fields of either.
pub fn bank_fields(rounds: usize) -> Option<[usize; 2]> {
    let entries = 1usize.checked_shl(u32::try_from(rounds).ok()?)?;
    Some([(entries / 2).max(2), (entries / 4).max(2)])
}

/// Whether round `round` writes bank `a`: rounds 0 and 1 do (round 0 only when
/// it is the last), and the fused rounds from round 2 write `b`, `a`, …
fn writes_a(round: usize) -> bool {
    round < 2 || round % 2 == 1
}

/// Low and high suffix-equality halves of each round, concatenated: round `k`
/// weights pair `i` by `eq(point[k + 1..], i)`. Returns the table and each
/// round's `(lo_offset, lo_bits, hi_offset, hi_bits)`, which are [`suffix_windows`].
pub fn suffix_equality(point: &[F128]) -> (Vec<F128>, Vec<[usize; 4]>) {
    let mut table = Vec::new();
    for round in 0..point.len() {
        let suffix = &point[round + 1..];
        let (lo, hi) = suffix.split_at(suffix.len() / 2);
        table.extend(equality(lo));
        table.extend(equality(hi));
    }
    (table, suffix_windows(point.len()))
}

/// The value-independent windows of [`suffix_equality`] for `rounds` rounds.
pub fn suffix_windows(rounds: usize) -> Vec<[usize; 4]> {
    let mut offset = 0;
    (0..rounds)
        .map(|round| {
            let bits = rounds - round - 1;
            let (lo_bits, hi_bits) = (bits / 2, bits - bits / 2);
            let window = [offset, lo_bits, offset + (1 << lo_bits), hi_bits];
            offset += (1 << lo_bits) + (1 << hi_bits);
            window
        })
        .collect()
}

pub(crate) fn suffix_fields(rounds: usize) -> Result<usize, ScheduleError> {
    if !(1..=MAX_POINT_BITS).contains(&rounds) {
        return Err(ScheduleError::at(0, Failure::TableShape));
    }
    suffix_windows(rounds)
        .last()
        .map(|&[_, _, hi, b]| hi + (1 << b))
        .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))
}

/// Whether each round's windows lie in the `len`-field table and split exactly
/// the round's pair bits.
fn windows_fit(rounds: usize, len: usize, windows: &[[usize; 4]]) -> bool {
    let inside = |offset: usize, bits: usize| {
        u32::try_from(bits)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .and_then(|fields| offset.checked_add(fields))
            .is_some_and(|end| end <= len)
    };
    windows.len() == rounds
        && windows
            .iter()
            .enumerate()
            .all(|(round, &[lo, lb, hi, hb])| {
                lb.checked_add(hb) == Some(rounds - round - 1) && inside(lo, lb) && inside(hi, hb)
            })
}

/// The low bits of a point table over `bits` coordinates: the low table covers
/// `bits - bits / 2` of them, the high table the rest.
pub fn point_lo_bits(bits: usize) -> usize {
    bits - bits / 2
}

/// Fields of a point table over `bits` coordinates: `eq` over the low bits,
/// then `eq` over the high bits.
pub fn point_fields(bits: usize) -> usize {
    let lo = point_lo_bits(bits);
    (1 << lo) + (1 << (bits - lo))
}

/// The point table of [`point_fields`] at `point`.
pub fn point_table(point: &[F128]) -> Vec<F128> {
    let (lo, hi) = point.split_at(point_lo_bits(point.len()));
    let mut table = equality(lo);
    table.extend(equality(hi));
    table
}

/// Field `index` of a leased table.
fn field(table: *const c_void, index: usize) -> *const c_void {
    table.wrapping_byte_add(index * size_of::<F128>())
}

/// The scratch field of the reduction counter, after the block partials.
const COUNTER: usize = WIDTH * MAX_BLOCKS;

/// The state field `state` inside a leased scratch.
fn state(scratch: *const c_void, state: State) -> *const c_void {
    field(scratch, COUNTER + 1 + state as usize)
}

/// The launch that clears the scratch's reduction counter. The last block of
/// every reduction clears it again, so a member clears it once, before its
/// first reduction, whatever the scratch held before.
fn reset(scratch: *const c_void) -> Launch {
    Launch::Reset(ResetArgs {
        counter: field(scratch, COUNTER),
    })
}

/// How a round reads its pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Mode {
    /// Decode entry pairs from the source; write them to `a` when `write`.
    Decode = 0,
    /// Decode four entries, bind them to two and write them to `a` when `write`.
    DecodeBind = 1,
    /// Read four entries of `a`, bind them to two and write them to `b`.
    Fused = 2,
    /// Decode eight entries, bind by `r0` then `r1` and write to `b`.
    DecodeBind2 = 3,
}

fn mode(round: usize) -> Mode {
    match round {
        0 => Mode::Decode,
        1 => Mode::DecodeBind,
        _ => Mode::Fused,
    }
}

/// How a two-column round decodes its source entries (`RamSource` in
/// `cuda/device/ram.cu`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SourceArgs {
    /// Output: the final words; cycle: the trace words. Both pack two `u64`
    /// per field, low first.
    words: *const c_void,
    /// Output: the window's I/O words, packed alike; cycle: `Inc` per cycle.
    extra: *const c_void,
    /// Output: the 64 bit-lift weights; cycle: the address point table.
    weights: *const c_void,
    /// Cycle: each chunk's starting value.
    chunks: *const c_void,
    ports: History,
    entries: u64,
    start: u64,
    end: u64,
    point_lo: u32,
    kind: u32,
    /// The bits of the point table at `weights` (cycle), which bound every
    /// decoded address; the kernel traps on a wider one.
    point_bits: u32,
    pad: u32,
}

/// The output source kind.
const OUTPUT: u32 = 0;
/// The cycle source kind.
const CYCLE: u32 = 1;

/// `RamPairArgs` in `cuda/device/ram.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PairArgs {
    a: [*const c_void; 2],
    b: [*const c_void; 2],
    eq: *const c_void,
    scratch: *const c_void,
    challenge: *const c_void,
    coefficient: *const c_void,
    point: *const c_void,
    out: *const c_void,
    source: SourceArgs,
    lo_offset: u64,
    hi_offset: u64,
    pairs: u64,
    lo_bits: u32,
    round: u32,
    mode: u32,
    write: u32,
}

/// `RamTerminalArgs` in `cuda/device/ram.cu`: `out[l]` binds the two fields of
/// `tables[l]`, and the last lane adds `extra` when it is set.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TerminalArgs {
    tables: [*const c_void; 3],
    challenge: *const c_void,
    out: *const c_void,
    extra: *const c_void,
    lanes: u32,
    pad: u32,
}

/// `RamPointArgs` in `cuda/device/ram.cu`: the point table at the draws, and,
/// when `pw` is set, `gamma` times the protected-word mask at the point.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PointArgs {
    draws: [*const c_void; MAX_POINT_BITS],
    table: *const c_void,
    ranges: *const c_void,
    gamma: *const c_void,
    pw: *const c_void,
    bits: u32,
    lo_bits: u32,
    range_count: u32,
    pad: u32,
}

/// `RamWordsArgs` in `cuda/device/ram.cu`: `dest = Σ_i eq(point, addr_i)
/// lift(word_i)` over `count` sparse `(addr, word)` fields, or over the dense
/// words at `start + i`. The kernel traps on an address of `point_bits` or more bits.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WordsArgs {
    words: *const c_void,
    weights: *const c_void,
    table: *const c_void,
    scratch: *const c_void,
    dest: *const c_void,
    count: u64,
    start: u64,
    point_lo: u32,
    dense: u32,
    point_bits: u32,
    pad: u32,
}

/// `RamChunkArgs` in `cuda/device/ram.cu`: each chunk's sum of the stored
/// `ra Inc`, then, with `scan`, their exclusive prefix plus the initial value.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ChunkArgs {
    source: SourceArgs,
    scratch: *const c_void,
    chunks: u64,
    scan: u32,
    pad: u32,
}

/// `RamValueArgs` in `cuda/device/ram.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ValueArgs {
    a: [*const c_void; 3],
    b: [*const c_void; 3],
    suffix: *const c_void,
    scratch: *const c_void,
    challenge: *const c_void,
    coefficient: *const c_void,
    point: *const c_void,
    out: *const c_void,
    params: *const c_void,
    trace: *const c_void,
    inc: *const c_void,
    weights: *const c_void,
    challenge0: *const c_void,
    shared_su: [*const c_void; 2],
    entries: u64,
    pairs: u64,
    ea: u64,
    eb: u64,
    la: u32,
    lb: u32,
    point_lo: u32,
    /// The bits of the point table at `weights`; the kernel traps on a wider address.
    point_bits: u32,
    round: u32,
    mode: u32,
    write: u32,
    pad: u32,
}

/// `RamResetArgs` in `cuda/device/ram.cu`: the reduction counter field the
/// launcher clears before a member's first reduction.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ResetArgs {
    counter: *const c_void,
}

const _: () = assert!(size_of::<SourceArgs>() == 8 * 8 + 3 * 8 + 4 * 4);
const _: () = assert!(size_of::<PairArgs>() == 10 * 8 + size_of::<SourceArgs>() + 3 * 8 + 4 * 4);
const _: () = assert!(size_of::<TerminalArgs>() == 6 * 8 + 2 * 4);
const _: () = assert!(size_of::<PointArgs>() == (MAX_POINT_BITS + 4) * 8 + 4 * 4);
const _: () = assert!(size_of::<WordsArgs>() == 7 * 8 + 4 * 4);
const _: () = assert!(size_of::<ChunkArgs>() == size_of::<SourceArgs>() + 2 * 8 + 2 * 4);
const _: () = assert!(size_of::<ValueArgs>() == 19 * 8 + 4 * 8 + 8 * 4);
const _: () = assert!(size_of::<ResetArgs>() == 8);

/// One kernel launch of a RAM step.
#[derive(Clone, Copy, Debug)]
pub enum Launch {
    Reset(ResetArgs),
    Pair(PairArgs),
    Terminal(TerminalArgs),
    Point(PointArgs),
    Words(WordsArgs),
    Chunks(ChunkArgs),
    Value(ValueArgs),
}

impl Launch {
    /// The launcher symbol in `cuda/device/ram.cu`.
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::Reset(_) => "bjg_ram_reset",
            Self::Pair(_) => "bjg_ram_pair",
            Self::Terminal(_) => "bjg_ram_terminal",
            Self::Point(_) => "bjg_ram_point",
            Self::Words(_) => "bjg_ram_words",
            Self::Chunks(_) => "bjg_ram_chunks",
            Self::Value(_) => "bjg_ram_value",
        }
    }
}

/// The only device calls a RAM step makes: kernel launches. None waits.
pub trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// kernel reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: &Launch, stream: *mut c_void) -> c_int;
}

#[cfg(feature = "cuda")]
mod raw {
    use super::*;
    extern "C" {
        pub(super) fn bjg_ram_reset(args: *const ResetArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_pair(args: *const PairArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_terminal(args: *const TerminalArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_point(args: *const PointArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_words(args: *const WordsArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_chunks(args: *const ChunkArgs, stream: *mut c_void) -> c_int;
        pub(super) fn bjg_ram_value(args: *const ValueArgs, stream: *mut c_void) -> c_int;
    }
}

/// The CUDA launchers of `cuda/device/ram.cu`. Without feature `cuda` each
/// launch reports `cudaErrorNoDevice`, as the runtime does without a GPU.
pub struct Cuda;

impl Kernels for Cuda {
    #[cfg(feature = "cuda")]
    unsafe fn launch(&self, launch: &Launch, stream: *mut c_void) -> c_int {
        crate::device::telemetry::called(launch.symbol());
        // SAFETY: forwarded from this function's contract; each launcher copies
        // its arguments by value.
        unsafe {
            match launch {
                Launch::Reset(args) => raw::bjg_ram_reset(args, stream),
                Launch::Pair(args) => raw::bjg_ram_pair(args, stream),
                Launch::Terminal(args) => raw::bjg_ram_terminal(args, stream),
                Launch::Point(args) => raw::bjg_ram_point(args, stream),
                Launch::Words(args) => raw::bjg_ram_words(args, stream),
                Launch::Chunks(args) => raw::bjg_ram_chunks(args, stream),
                Launch::Value(args) => raw::bjg_ram_value(args, stream),
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    unsafe fn launch(&self, _: &Launch, _: *mut c_void) -> c_int {
        ERROR_NO_DEVICE
    }
}

/// Enqueues `launches` in order and returns the first failing status.
///
/// # Safety
/// As for [`Kernels::launch`], for every launch.
unsafe fn launch_all(kernels: &impl Kernels, stream: *mut c_void, launches: &[Launch]) -> c_int {
    for launch in launches {
        // SAFETY: forwarded from this function's contract.
        let status = unsafe { kernels.launch(launch, stream) };
        if status != SUCCESS {
            return status;
        }
    }
    SUCCESS
}

/// The banks, equality point, suffix table and scratch of a two-column member.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairRegions<T> {
    pub(crate) a: [T; 2],
    pub(crate) b: [T; 2],
    /// The equality point, one field per round.
    pub(crate) point: T,
    /// The table of [`suffix_equality`] at `point`.
    pub(crate) eq: T,
    pub(crate) scratch: T,
}

impl<T: Table> PairRegions<T> {
    fn all(&self) -> impl Iterator<Item = T> + '_ {
        let banks = self.a.iter().chain(&self.b).copied();
        banks.chain([self.point, self.eq, self.scratch])
    }

    fn written(&self) -> impl Iterator<Item = T> + '_ {
        self.a.iter().chain(&self.b).copied().chain([self.scratch])
    }

    fn bank(&self, step: &impl Slots<T>, a: bool) -> Result<[*const c_void; 2], Failure> {
        let [x, y] = if a { self.a } else { self.b };
        Ok([step.input(x)?, step.input(y)?])
    }
}

/// Where a two-column member reads its entries.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PairSource<T> {
    Output(OutputRegions<T>),
    Cycle(CycleRegions<T>),
}

impl<T: Table> PairSource<T> {
    fn regions(&self) -> Vec<T> {
        match self {
            Self::Output(source) => source.regions(),
            Self::Cycle(source) => source.regions(),
        }
    }

    fn written(&self) -> Vec<T> {
        match self {
            Self::Output(source) => vec![source.table],
            Self::Cycle(source) => vec![source.table, source.chunks],
        }
    }

    fn valid(&self, rounds: usize) -> bool {
        match self {
            Self::Output(source) => source.valid(rounds),
            Self::Cycle(source) => source.valid(rounds),
        }
    }

    /// The member kind this source decodes.
    fn kind(&self) -> Kind {
        match self {
            Self::Output(_) => Kind::Output,
            Self::Cycle(_) => Kind::Cycle,
        }
    }
}

/// The checked launches of a two-column plan over fixed tables.
pub(crate) struct PairCore<'a, T> {
    plan: &'a RamPlan,
    tables: PairRegions<T>,
    source: PairSource<T>,
    windows: Vec<[usize; 4]>,
}

impl<'a, T: Table> PairCore<'a, T> {
    /// Refuses a plan of another kind than the source, read-only or short
    /// banks, scratch or written source tables, a point of another length,
    /// windows other than the plan's or that leave the table, and any two
    /// overlapping regions. The plan fixes the terminal arity: one field for the
    /// output check and at most the two columns for the cycle rounds.
    pub(crate) fn new(
        plan: &'a RamPlan,
        tables: PairRegions<T>,
        source: PairSource<T>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        let rounds = plan.member().rounds;
        let mut written = tables.written().chain(source.written());
        let sized = bank_fields(rounds).is_some_and(|[a, b]| {
            tables.a.iter().all(|t| t.region().fields >= a)
                && tables.b.iter().all(|t| t.region().fields >= b)
        });
        let valid = plan.member().kind == source.kind()
            && written.all(|table| !table.region().read_only)
            && sized
            && tables.scratch.region().fields >= SCRATCH_FIELDS
            && tables.point.region().fields == rounds
            && windows == suffix_windows(rounds)
            && windows_fit(rounds, tables.eq.region().fields, &windows)
            && source.valid(rounds)
            && disjoint(tables.all().chain(source.regions()).map(Table::region));
        valid
            .then_some(Self {
                plan,
                tables,
                source,
                windows,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Every region the steps lease.
    pub(crate) fn regions(&self) -> Vec<T> {
        let mut regions: Vec<_> = self.tables.all().collect();
        regions.extend(self.source.regions());
        regions
    }

    /// Matches the step's op against the plan and enqueues its launches.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        self.emit(step, kernels, self.plan.step_for(step.index(), step.op())?)
    }

    pub(crate) fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        local: RamStep,
    ) -> Result<(i32, u8), Failure> {
        let (launches, width) = match local {
            RamStep::Round { round, bind } => (self.round(step, round, bind)?, 3),
            RamStep::Terminal {
                first, len, bind, ..
            } => (self.terminal(step, first, len, bind)?, 0),
        };
        let (_, stream) = step.destination();
        // SAFETY: every address is a leased input, a draw slot or this step's
        // destination, sized and disjoint as `new` checked.
        Ok((unsafe { launch_all(kernels, stream, &launches) }, width))
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        round: usize,
        bind: Option<usize>,
    ) -> Result<Vec<Launch>, Failure> {
        let tables = &self.tables;
        let member = self.plan.member();
        let rounds = member.rounds;
        let scratch = step.input(tables.scratch)?;
        let [lo, lo_bits, hi, _] = *self.windows.get(round).ok_or(Failure::TableShape)?;
        let mode = mode(round);
        let (from, to) = match mode {
            Mode::Fused => {
                let from_a = writes_a(round - 1);
                (tables.bank(step, from_a)?, tables.bank(step, !from_a)?)
            }
            _ => (tables.bank(step, true)?, tables.bank(step, false)?),
        };
        let challenge = bind.map_or(Ok(ptr::null()), |bind| step.draw(bind))?;
        let coefficient = step.draw(member.coefficient)?;
        let mut launches = Vec::new();
        if round == 0 {
            launches.push(reset(scratch));
        }
        let source = match &self.source {
            PairSource::Output(source) => source.decode(step, rounds)?,
            PairSource::Cycle(source) => {
                let decode = source.decode(step, rounds)?;
                if round == 0 {
                    launches.extend(source.prepare(step, scratch, decode, self.plan.point())?);
                }
                decode
            }
        };
        let (out, _) = step.destination();
        launches.push(Launch::Pair(PairArgs {
            a: from,
            b: to,
            eq: step.input(tables.eq)?,
            scratch,
            challenge,
            coefficient,
            point: step.input(tables.point)?,
            out: out.cast_const(),
            source,
            lo_offset: lo as u64,
            hi_offset: hi as u64,
            pairs: 1 << (rounds - round - 1),
            lo_bits: lo_bits as u32,
            round: round as u32,
            mode: mode as u32,
            write: u32::from(mode == Mode::DecodeBind || rounds == 1),
        }));
        Ok(launches)
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        first: usize,
        len: usize,
        bind: usize,
    ) -> Result<Vec<Launch>, Failure> {
        let bank = self
            .tables
            .bank(step, writes_a(self.plan.member().rounds - 1))?;
        let challenge = step.draw(bind)?;
        let (out, _) = step.destination();
        let mut terminal = TerminalArgs {
            tables: [ptr::null(); 3],
            challenge,
            out: out.cast_const(),
            extra: ptr::null(),
            lanes: len as u32,
            pad: 0,
        };
        match &self.source {
            PairSource::Output(source) => {
                // The one output is `D(r)` plus the window's lifted I/O words.
                let scratch = step.input(self.tables.scratch)?;
                let mut launches = source.terminal(step, scratch, self.plan.challenges())?;
                terminal.tables[0] = bank[1];
                terminal.extra = state(scratch, State::Base);
                launches.push(Launch::Terminal(terminal));
                Ok(launches)
            }
            PairSource::Cycle(_) => {
                let columns = bank.get(first..first + len).ok_or(Failure::TableShape)?;
                for (slot, column) in terminal.tables.iter_mut().zip(columns) {
                    *slot = *column;
                }
                Ok(vec![Launch::Terminal(terminal)])
            }
        }
    }
}

/// The point launch at `draws`, low bit first, into `table`.
fn point_launch<T>(
    step: &impl Slots<T>,
    draws: impl ExactSizeIterator<Item = usize>,
    table: *const c_void,
) -> Result<PointArgs, Failure> {
    let bits = draws.len();
    if !(1..=MAX_POINT_BITS).contains(&bits) {
        return Err(Failure::TableShape);
    }
    let mut slots = [ptr::null(); MAX_POINT_BITS];
    for (slot, draw) in slots.iter_mut().zip(draws) {
        *slot = step.draw(draw)?;
    }
    Ok(PointArgs {
        draws: slots,
        table,
        ranges: ptr::null(),
        gamma: ptr::null(),
        pw: ptr::null(),
        bits: bits as u32,
        lo_bits: point_lo_bits(bits) as u32,
        range_count: 0,
        pad: 0,
    })
}

/// A producer over its `core` field and the `inputs` that core leases.
macro_rules! producer {
    ($name:ident) => {
        impl<'a> $name<'a> {
            pub(crate) fn batch_inputs(
                &self,
            ) -> &[&'a $crate::device::DeviceTable<jolt_field::F128>] {
                &self.inputs
            }

            pub(crate) fn emit_batch(
                &self,
                step: &impl $crate::device::schedule::outer::Slots<
                    &'a $crate::device::DeviceTable<jolt_field::F128>,
                >,
                local: $crate::device::schedule::ram::RamStep,
            ) -> Result<(i32, u8), binary_jolt_transcript::schedule::Failure> {
                self.core
                    .emit(step, &$crate::device::schedule::ram::Cuda, local)
            }
        }

        impl $crate::device::schedule::Producer for $name<'_> {
            fn inputs(&self) -> &[&$crate::device::DeviceTable<jolt_field::F128>] {
                &self.inputs
            }

            fn check_schedule(
                &self,
                schedule: &binary_jolt_transcript::schedule::Schedule,
            ) -> Result<(), $crate::device::schedule::ScheduleError> {
                self.core.plan.check_schedule(schedule)
            }

            fn enqueue(
                &self,
                step: $crate::device::schedule::ProducerStep<'_>,
            ) -> Result<(i32, u8), binary_jolt_transcript::schedule::Failure> {
                self.core
                    .enqueue(&step, &$crate::device::schedule::ram::Cuda)
            }
        }
    };
}
use producer;

#[cfg(all(test, feature = "test-utils"))]
mod tests;
