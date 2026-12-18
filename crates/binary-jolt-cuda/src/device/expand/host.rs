//! The host half of trace expansion: the compact inputs that [`ExpandInput::build`]
//! derives from the CPU's trace words, and [`run_reference`], the definition of
//! `cuda/device/expand.cu` that the host-model tests run.
//!
//! Both replay one segment at a time with [`Replay`]. The builder starts each
//! segment from register values and a word-0 carry that agree with the CPU's
//! words, then records every RAM read that differs from the carry on the tape
//! and every other word the replay gets wrong as a patch. The device runs the
//! same replay from the same checkpoints, so it reproduces the CPU's words.

use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::{BitsRow, Chunk, Layout, SHEET_COLUMNS};
use binary_jolt_pcs::advise_large_buffer;
use rayon::prelude::*;
use thiserror::Error;

/// Cycles one warp expands in order.
pub(crate) const SEGMENT: usize = 1024;
/// Architectural registers; every configuration selects 5-bit registers.
pub(crate) const REGISTERS: usize = 32;
/// A checkpoint: the registers, the word-0 carry and the tape offset.
pub(crate) const CHECKPOINT_WORDS: usize = REGISTERS + 2;
/// A static row: `pc`, the fall-through PC and `rs1 | rs2 << 8 | rd << 16 | store << 24`.
pub(crate) const STATIC_WORDS: usize = 3;
/// The trace words of a Zicclsm trace: six replay words and two delayed words.
pub(crate) const MAX_WORDS: usize = 8;
/// The trace words of every other configuration.
pub(crate) const BASE_WORDS: usize = 6;
/// The compact input tables.
pub(crate) const INPUTS: usize = 5;
/// The most chunks of one read-address index (`binary_jolt_arith::layout::MAX_CHUNKS`).
pub(crate) const MAX_CHUNKS: usize = 12;

const RAM_READ: usize = 3;
const NEXT_PC: usize = 4;
const INC: usize = 5;
const PREV_ADDRESS: usize = 6;
const PREV_FT2: usize = 7;

/// Why the host declines to expand a trace; the proof then keeps its CPU words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub(crate) enum Declined {
    #[error("the rows hold {rows} rows, fewer than {cycles} cycles on {sheets} sheets")]
    Rows {
        rows: usize,
        cycles: usize,
        sheets: usize,
    },
    #[error("the layout has more read-address chunks than the kernel decodes")]
    Chunks,
    #[error("bytecode row {row} selects a register outside the 32 architectural ones")]
    Register { row: usize },
    #[error("the CPU trace has no words for cycle {cycle}")]
    Truth { cycle: usize },
    #[error("the trace reads more than {limit} RAM words off the tape")]
    Tape { limit: usize },
    #[error("the trace needs more than {limit} patches")]
    Patches { limit: usize },
}

/// The most tape words and patches that [`ExpandInput::build`] collects
/// before it declines the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    pub tape: usize,
    pub patches: usize,
}

/// The tape words and patches that the segments built so far have taken,
/// shared by the parallel builders so that they stop soon after the sum passes
/// the [`Limits`].
struct Budget {
    limits: Limits,
    tape: AtomicUsize,
    patches: AtomicUsize,
}

impl Budget {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            tape: AtomicUsize::new(0),
            patches: AtomicUsize::new(0),
        }
    }

    /// Declines `tape` tape words or `patches` patches beyond the limits,
    /// the tape first.
    fn check(&self, tape: usize, patches: usize) -> Result<(), Declined> {
        let Limits {
            tape: tape_limit,
            patches: patch_limit,
        } = self.limits;
        if tape > tape_limit {
            Err(Declined::Tape { limit: tape_limit })
        } else if patches > patch_limit {
            Err(Declined::Patches { limit: patch_limit })
        } else {
            Ok(())
        }
    }

    /// Adds one segment's entries to the totals and checks them.
    fn spend(&self, tape: usize, patches: usize) -> Result<(), Declined> {
        let tape = self.tape.fetch_add(tape, Ordering::Relaxed) + tape;
        let patches = self.patches.fetch_add(patches, Ordering::Relaxed) + patches;
        self.check(tape, patches)
    }
}

/// The read-address geometry and trace extent of one expansion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub cycles: usize,
    pub sheets: usize,
    pub words: usize,
    /// Chunks packed as `start | bits << 16`, lowest digit first.
    pub bytecode: Vec<u32>,
    pub ram: Vec<u32>,
    pub pos: [u32; 2],
    pub suffix: Option<ConstantSuffix>,
}

/// A suffix whose bytecode index and expanded words repeat, including shifted reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConstantSuffix {
    pub start: usize,
    pub index: u32,
    pub words: [u64; MAX_WORDS],
}

fn packed(chunk: Chunk) -> u32 {
    u32::from(chunk.start()) | u32::from(chunk.bits()) << 16
}

impl Geometry {
    /// The geometry of a `cycles`-cycle trace under `layout`, whose committed
    /// rows hold its sheets first, `cycles` rows each, and `rows` rows in all
    /// (family growth sheets follow the trace's).
    pub(crate) fn new(layout: &Layout, cycles: usize, rows: usize) -> Result<Self, Declined> {
        let sheets = 1_usize << layout.log_sheets();
        if cycles == 0
            || cycles
                .checked_mul(sheets)
                .is_none_or(|native| native > rows)
        {
            return Err(Declined::Rows {
                rows,
                cycles,
                sheets,
            });
        }
        let (bytecode, ram) = (layout.bytecode_ra(), layout.ram_ra());
        if bytecode.len() > MAX_CHUNKS || ram.len() > MAX_CHUNKS {
            return Err(Declined::Chunks);
        }
        let [low, high] = layout.pos_ra();
        Ok(Self {
            cycles,
            sheets,
            words: if layout.configuration().zicclsm() {
                MAX_WORDS
            } else {
                BASE_WORDS
            },
            bytecode: bytecode.iter().copied().map(packed).collect(),
            ram: ram.iter().copied().map(packed).collect(),
            pos: [packed(low), packed(high)],
            suffix: None,
        })
    }

    pub(crate) fn prefix(&self) -> usize {
        self.suffix.map_or(self.cycles, |suffix| suffix.start)
    }

    /// Cycles per segment: [`SEGMENT`], or the whole trace when it is shorter.
    pub(crate) fn segment(&self) -> usize {
        SEGMENT.min(self.cycles)
    }

    pub(crate) fn segments(&self) -> usize {
        self.prefix().div_ceil(self.segment())
    }
}

/// Sheet-major committed rows and the trace's cycle count.
#[derive(Clone, Copy)]
pub(crate) struct HostRows<'a>(pub &'a [BitsRow], pub usize);

impl<'a> HostRows<'a> {
    /// The rows of `cycles` on `sheet`, empty past the table.
    fn sheet(self, sheet: usize, cycles: &Range<usize>) -> &'a [BitsRow] {
        let base = sheet * self.1;
        self.0
            .get(base + cycles.start..base + cycles.end)
            .unwrap_or_default()
    }
}

/// The CPU's trace words, in [`crate::device::expand`] word order.
pub(crate) trait CpuWords: Sync {
    /// Supplied rows can be replayed from different initial states.
    fn canonical_rows(&self, _rows: &[BitsRow]) -> bool {
        false
    }

    /// Writes the words of cycles `first..first + out.len()`, or returns the
    /// first of them that has none.
    fn fill(&self, first: usize, out: &mut [[u64; MAX_WORDS]]) -> Result<(), usize>;

    fn base_columns(
        &self,
        _first: usize,
        _len: usize,
    ) -> Option<Result<[&[u64]; BASE_WORDS], usize>> {
        None
    }

    fn replay_inputs(
        &self,
        _rows: HostRows<'_>,
        _near: &Range<usize>,
        _cycles: &Range<usize>,
        _out: &mut Indices,
        _delayed: bool,
    ) -> Option<&[u64]> {
        None
    }
}

#[cfg(test)]
impl<F: Fn(usize) -> Option<[u64; MAX_WORDS]> + Sync> CpuWords for F {
    fn fill(&self, first: usize, out: &mut [[u64; MAX_WORDS]]) -> Result<(), usize> {
        for (cycle, words) in (first..).zip(out) {
            *words = self(cycle).ok_or(cycle)?;
        }
        Ok(())
    }
}

/// The parity decode of one chunk's stored indicators, where bit `k - 1` is
/// indicator `k`: bit `i` of the digit is the parity of the indicators `k`
/// with bit `i` set, so the digit is the XOR of every stored `k`.
fn digit(stored: u64) -> u64 {
    let (mut xor, mut rest) = (0, stored);
    while rest != 0 {
        xor ^= u64::from(rest.trailing_zeros()) + 1;
        rest &= rest - 1;
    }
    xor
}

/// Adds the digits of one packed chunk (`start | bits << 16`) to `out` at bit
/// `from`, and returns whether some row stores more than one indicator. The
/// digit of a row that stores at most one is its bit length, so only
/// `PARITY` pays for the general decode.
fn add_digits<const PARITY: bool>(
    chunk: u32,
    from: u32,
    rows: &[BitsRow],
    out: &mut [u64],
) -> bool {
    let column = (chunk & 0xffff) as usize % SHEET_COLUMNS;
    let indicators = (1_u64 << ((1_u32 << (chunk >> 16)) - 1)) - 1;
    let (word, offset) = (column / 64, (column % 64) as u32);
    // A chunk lies in one sheet, so it spills into an existing word or not at all.
    let spill = indicators.leading_zeros() < offset;
    let mut several = 0;
    let stored = |row: &BitsRow| {
        let low = row[word] >> offset;
        let high = if spill {
            row[word + 1] << (64 - offset)
        } else {
            0
        };
        (low | high) & indicators
    };
    for (out, stored) in out.iter_mut().zip(rows.iter().map(stored)) {
        several |= stored & stored.wrapping_sub(1);
        let digit = if PARITY {
            digit(stored)
        } else {
            u64::from(stored.bit_width())
        };
        *out |= digit << from;
    }
    several != 0
}

/// Decodes one read-address index of `cycles` into `out`: the parity decode of
/// `Layout::bytecode_index` and its kin, each of the `chunks` read from its own
/// sheet, lowest digit first.
pub(super) fn decode(
    chunks: &[u32],
    rows: HostRows<'_>,
    cycles: &Range<usize>,
    out: &mut Vec<u64>,
) {
    let mut read = |add: fn(u32, u32, &[BitsRow], &mut [u64]) -> bool| {
        out.clear();
        out.resize(cycles.len(), 0);
        let (mut from, mut several) = (0, false);
        for &chunk in chunks {
            let sheet = (chunk & 0xffff) as usize / SHEET_COLUMNS;
            several |= add(chunk, from, rows.sheet(sheet, cycles), out);
            from += chunk >> 16;
        }
        several
    };
    if read(add_digits::<false>) {
        let _ = read(add_digits::<true>);
    }
}

/// One static row as the kernel reads it, zero past the table.
#[derive(Clone, Copy, Default)]
struct Static {
    pc: u64,
    fall_through: u64,
    rs1: usize,
    rs2: usize,
    rd: usize,
    store: bool,
}

/// The static table that the kernel gathers from, one row of
/// [`STATIC_WORDS`] words per bytecode row.
pub(crate) fn static_table(rows: &[BytecodeRow]) -> Result<Vec<u64>, Declined> {
    let encode = |(index, row): (usize, &BytecodeRow)| {
        if [row.rs1, row.rs2, row.rd]
            .iter()
            .any(|&r| usize::from(r) >= REGISTERS)
        {
            return Err(Declined::Register { row: index });
        }
        let store = row.variant.is_some_and(|variant| variant.is_store());
        let registers = u64::from(row.rs1)
            | u64::from(row.rs2) << 8
            | u64::from(row.rd) << 16
            | u64::from(store) << 24;
        Ok([row.pc, row.fall_through_pc, registers])
    };
    let table = rows
        .par_iter()
        .enumerate()
        .with_min_len(2048)
        .map(encode)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(table.into_flattened())
}

fn fetch(statics: &[u64], index: u64) -> Static {
    let at = usize::try_from(index)
        .ok()
        .and_then(|index| index.checked_mul(STATIC_WORDS));
    let Some(&[pc, fall_through, registers]) = at.and_then(|at| statics.get(at..at + 3)) else {
        return Static::default();
    };
    Static {
        pc,
        fall_through,
        rs1: (registers & 31) as usize,
        rs2: (registers >> 8 & 31) as usize,
        rd: (registers >> 16 & 31) as usize,
        store: registers >> 24 & 1 != 0,
    }
}

/// The segment state at a cycle: the register file, the value that the latest
/// index-0 cycle read, and the next tape entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct State {
    registers: [u64; REGISTERS],
    carry: u64,
    offset: u64,
}

impl State {
    #[cfg(test)]
    fn from_checkpoint(words: &[u64]) -> Self {
        let mut registers = [0; REGISTERS];
        registers[1..].copy_from_slice(&words[1..REGISTERS]);
        Self {
            registers,
            carry: words[REGISTERS],
            offset: words[REGISTERS + 1],
        }
    }

    fn read(&self, register: usize) -> u64 {
        if register == 0 {
            0
        } else {
            self.registers[register]
        }
    }
}

/// The sequential replay that one warp of `cuda/device/expand.cu` performs.
struct Replay<'a> {
    geometry: &'a Geometry,
    rows: HostRows<'a>,
    statics: &'a [u64],
    last_next_pc: u64,
}

/// The decoded indices of a walk's cycles and their neighbours, reused from
/// one walk to the next.
#[derive(Default)]
pub(crate) struct Indices {
    pub(super) bytecode: Vec<u64>,
    pub(super) ram: Vec<u64>,
    /// The doubleword positions, decoded only for the delayed words.
    pub(super) pos: Vec<u64>,
}

/// A cycle of a segment walk: its decoded row, the next cycle's fetched PC
/// and the two delayed words, which are zero outside Zicclsm.
struct Step {
    cycle: usize,
    /// The bytecode index, which only the reference kernel writes out.
    #[cfg(test)]
    bytecode: u64,
    ram_index: u64,
    inc: u64,
    fetched: Static,
    next_pc: u64,
    prev_address: u64,
    prev_ft2: u64,
}

impl Replay<'_> {
    /// The cycles of `cycles` in order, with each index decoded once.
    fn walk<'s, const DELAYED: bool>(
        &'s self,
        cycles: Range<usize>,
        indices: &'s mut Indices,
        packed: impl FnOnce(&Range<usize>, &Range<usize>, &mut Indices) -> Option<&'s [u64]>,
    ) -> impl Iterator<Item = Step> + 's {
        let geometry = self.geometry;
        // Two cycles back for the delayed words and one ahead for the next PC.
        let back = if DELAYED { cycles.start.min(2) } else { 0 };
        let near = cycles.start - back..(cycles.end + 1).min(geometry.cycles);
        let packed_incs = packed(&near, &cycles, indices);
        let row_incs = if packed_incs.is_none() {
            decode(&geometry.bytecode, self.rows, &near, &mut indices.bytecode);
            decode(&geometry.ram, self.rows, &near, &mut indices.ram);
            if DELAYED {
                decode(&geometry.pos, self.rows, &near, &mut indices.pos);
            }
            self.rows.sheet(0, &cycles)
        } else {
            &[]
        };
        let Indices { bytecode, ram, pos } = &*indices;
        let fetched = |at: usize| bytecode.get(at).map(|&index| fetch(self.statics, index));
        let fall_through = |at: Option<usize>| {
            let fetched = at.filter(|_| DELAYED).and_then(fetched);
            fetched.map_or(0, |fetched| fetched.fall_through)
        };
        let mut prev_ft1 = fall_through(back.checked_sub(1));
        let mut prev_ft2 = fall_through(back.checked_sub(2));
        let mut next = fetched(back);
        (back..)
            .zip(cycles)
            .zip(&ram[back..])
            .map(move |((at, cycle), &ram_index)| {
                let inc =
                    packed_incs.map_or_else(|| row_incs[at - back][0], |incs| incs[at - back]);
                let row = next.unwrap_or_default();
                next = fetched(at + 1);
                let step = Step {
                    cycle,
                    #[cfg(test)]
                    bytecode: bytecode[at],
                    ram_index,
                    inc,
                    fetched: row,
                    next_pc: next.map_or(self.last_next_pc, |next| next.pc),
                    prev_address: if DELAYED && at != 0 {
                        (ram[at - 1] << 3) ^ (pos[at - 1] & 7)
                    } else {
                        0
                    },
                    prev_ft2,
                };
                prev_ft2 = prev_ft1;
                prev_ft1 = if DELAYED { row.fall_through } else { 0 };
                step
            })
    }

    /// Expands `step` from `state` and advances it.
    fn step(state: &mut State, step: &Step, read: u64) -> [u64; MAX_WORDS] {
        let fetched = step.fetched;
        let mut words = [0; MAX_WORDS];
        words[0] = state.read(fetched.rs1);
        words[1] = state.read(fetched.rs2);
        words[2] = state.read(fetched.rd);
        words[RAM_READ] = read;
        words[NEXT_PC] = step.next_pc;
        words[INC] = step.inc;
        words[PREV_ADDRESS] = step.prev_address;
        words[PREV_FT2] = step.prev_ft2;
        if step.ram_index == 0 {
            state.carry = words[RAM_READ];
        }
        if !fetched.store && fetched.rd != 0 {
            state.registers[fetched.rd] ^= step.inc;
        }
        words
    }
}

/// The compact inputs of one expansion, in the layout the kernel reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpandInput {
    pub statics: Vec<u64>,
    pub checkpoints: Vec<u64>,
    pub explicit: Vec<u64>,
    pub tape: Vec<u64>,
    /// `(cycle << 3 | word, value)` pairs.
    pub patches: Vec<u64>,
    pub last_next_pc: u64,
}

/// Reusable host buffers for [`ExpandInput::build_reusing`] across cuts of one block.
#[derive(Debug, Default)]
pub(crate) struct ExpandScratch {
    pub checkpoints: Vec<u64>,
    pub explicit: Vec<u64>,
    pub tape: Vec<u64>,
    pub patches: Vec<u64>,
}

fn reuse_zeroed_words(mut buf: Vec<u64>, len: usize) -> Vec<u64> {
    const ZERO_STRIPE_WORDS: usize = 1 << 18;
    if buf.capacity() >= len {
        buf.resize(len, 0);
        buf.par_chunks_mut(ZERO_STRIPE_WORDS)
            .for_each(|stripe| stripe.fill(0));
        buf
    } else {
        drop(buf);
        vec![0; len]
    }
}

/// Segments that one parallel task builds in order.
const BLOCK_SEGMENTS: usize = 8;
/// Replay blocks processed per parallel wave so background prebuild can widen
/// promptly once the preceding proof leaves its host-heavy stages.
const REPLAY_WAVE_BLOCKS: usize = 512;

/// Parallel execution hook allowing background prebuild waves to switch pools
/// once the active cut enters its card-bound tail.
pub(crate) trait PrebuildRunner {
    fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R;
}

struct InlineRunner;

impl PrebuildRunner for InlineRunner {
    fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        work()
    }
}

/// The tape entries and patches of one segment.
#[derive(Clone, Copy, Default)]
struct Summary {
    first_zero: Option<u64>,
    last_zero: Option<u64>,
    /// The cycles up to and including the first index-0 cycle, or all of
    /// them, whose RAM reads wait for the segment's carry.
    head: usize,
    /// The tape words of the cycles after the head.
    tape: usize,
    patches: usize,
}

/// One block's tape words after each segment's head, its patches and its
/// head reads, in cycle order.
#[derive(Default)]
struct Block {
    tape: Vec<u64>,
    patches: Vec<u64>,
    head: Vec<u64>,
}

impl ExpandInput {
    /// Builds the inputs from `rows` and the CPU's words in one pass over the
    /// prefix. `statics` is [`static_table`] of the program's bytecode.
    /// Declines the trace once the tape or patch list passes `limits`.
    pub(crate) fn build(
        geometry: &Geometry,
        rows: HostRows<'_>,
        statics: Vec<u64>,
        truth: &impl CpuWords,
        limits: Limits,
    ) -> Result<Self, Declined> {
        Self::build_reusing(
            geometry,
            rows,
            statics,
            truth,
            limits,
            ExpandScratch::default(),
        )
    }

    /// Like [`Self::build`], reusing host buffer capacities from a prior chunk
    /// of the same block to avoid fresh page faults.
    pub(crate) fn build_reusing(
        geometry: &Geometry,
        rows: HostRows<'_>,
        statics: Vec<u64>,
        truth: &impl CpuWords,
        limits: Limits,
        scratch: ExpandScratch,
    ) -> Result<Self, Declined> {
        Self::build_reusing_with(
            geometry,
            rows,
            statics,
            truth,
            limits,
            scratch,
            &InlineRunner,
        )
    }

    /// Like [`Self::build_reusing`], executing each parallel wave through
    /// `runner` so background prebuild can widen pools between waves.
    pub(crate) fn build_reusing_with(
        geometry: &Geometry,
        rows: HostRows<'_>,
        statics: Vec<u64>,
        truth: &impl CpuWords,
        limits: Limits,
        scratch: ExpandScratch,
        runner: &impl PrebuildRunner,
    ) -> Result<Self, Declined> {
        let ExpandScratch {
            checkpoints: spare_checkpoints,
            explicit: spare_explicit,
            mut tape,
            mut patches,
        } = scratch;
        let cycles = geometry.cycles;
        let mut last = [[0; MAX_WORDS]];
        truth
            .fill(cycles - 1, &mut last)
            .map_err(|cycle| Declined::Truth { cycle })?;
        let replay = Replay {
            geometry,
            rows,
            statics: &statics,
            last_next_pc: last[0][NEXT_PC],
        };
        let length = geometry.segment();
        let segments = geometry.segments();
        let prefix = geometry.prefix();
        // A segment is the whole trace or a multiple of 64 cycles, so each
        // block owns whole words of the explicit bitmap.
        let block_words = (BLOCK_SEGMENTS * length).div_ceil(64);
        let mut summaries = vec![Summary::default(); segments];
        let (mut checkpoints, mut explicit) = runner.run(|| {
            let checkpoints = reuse_zeroed_words(spare_checkpoints, segments * CHECKPOINT_WORDS);
            let explicit = reuse_zeroed_words(spare_explicit, prefix.div_ceil(64));
            (checkpoints, explicit)
        });
        let budget = Budget::new(limits);
        let replay_span = tracing::info_span!("cuda.trace.expand.build.replay", prefix);
        let blocks = replay_span.in_scope(|| {
            let total_blocks = segments.div_ceil(BLOCK_SEGMENTS);
            let mut blocks = Vec::with_capacity(total_blocks);
            let mut block_base = 0;
            while block_base < total_blocks {
                let block_end = (block_base + REPLAY_WAVE_BLOCKS).min(total_blocks);
                let seg0 = block_base * BLOCK_SEGMENTS;
                let seg1 = (block_end * BLOCK_SEGMENTS).min(segments);
                let exp0 = block_base * block_words;
                let exp1 = (block_end * block_words).min(explicit.len());
                let wave_summaries = &mut summaries[seg0..seg1];
                let wave_checkpoints =
                    &mut checkpoints[seg0 * CHECKPOINT_WORDS..seg1 * CHECKPOINT_WORDS];
                let wave_explicit = &mut explicit[exp0..exp1];
                let wave = runner.run(|| {
                    wave_summaries
                        .par_chunks_mut(BLOCK_SEGMENTS)
                        .zip(wave_checkpoints.par_chunks_mut(BLOCK_SEGMENTS * CHECKPOINT_WORDS))
                        .zip(wave_explicit.par_chunks_mut(block_words))
                        .enumerate()
                        .map_init(
                            || (Vec::new(), Indices::default()),
                            |(words, indices),
                             (local_block, ((summaries, checkpoints), explicit))| {
                                let first = (block_base + local_block) * BLOCK_SEGMENTS * length;
                                let mut builder = Builder {
                                    replay: &replay,
                                    truth,
                                    indices,
                                    explicit,
                                    first,
                                    block: Block::default(),
                                };
                                let segments =
                                    summaries.iter_mut().zip(checkpoints.as_chunks_mut().0);
                                for (start, (summary, checkpoint)) in
                                    (first..).step_by(length).zip(segments)
                                {
                                    let end = (start + length).min(prefix);
                                    *summary = builder.segment(start..end, checkpoint, words)?;
                                    budget.spend(summary.tape, summary.patches)?;
                                }
                                Ok(builder.block)
                            },
                        )
                        .collect::<Result<Vec<_>, Declined>>()
                })?;
                blocks.extend(wave);
                block_base = block_end;
            }
            Ok::<_, Declined>(blocks)
        })?;

        let _assemble = tracing::info_span!("cuda.trace.expand.build.assemble", prefix).entered();
        let carries: Vec<_> = summaries
            .chunks(BLOCK_SEGMENTS)
            .scan(None, |tail, summaries| {
                let incoming = *tail;
                *tail = summaries
                    .iter()
                    .rev()
                    .find_map(|summary| summary.last_zero)
                    .or(*tail);
                Some(incoming)
            })
            .collect();
        let block_tape: Vec<_> = runner.run(|| {
            blocks
                .par_iter()
                .zip(carries)
                .zip(summaries.par_chunks(BLOCK_SEGMENTS))
                .zip(checkpoints.par_chunks_mut(BLOCK_SEGMENTS * CHECKPOINT_WORDS))
                .map(|(((block, carry), summaries), checkpoints)| {
                    block.plan_tape(carry, summaries, checkpoints)
                })
                .collect()
        });
        let total = block_tape.iter().sum();
        let patch_count = blocks.iter().map(|block| block.patches.len() / 2).sum();
        budget.check(total, patch_count)?;

        tape.clear();
        let reused_tape = tape.capacity() >= total;
        if !reused_tape {
            tape.reserve_exact(total);
        }
        let mut rest = &mut tape.spare_capacity_mut()[..total];
        if !reused_tape {
            advise_large_buffer(rest);
        }
        let outs: Vec<_> = block_tape
            .into_iter()
            .scan(0, |offset, len| {
                let (out, tail) = std::mem::take(&mut rest).split_at_mut(len);
                rest = tail;
                let start = *offset;
                *offset += len;
                Some((start, out))
            })
            .collect();
        runner.run(|| {
            blocks
                .par_iter()
                .zip(outs)
                .zip(summaries.par_chunks(BLOCK_SEGMENTS))
                .zip(checkpoints.par_chunks_mut(BLOCK_SEGMENTS * CHECKPOINT_WORDS))
                .zip(explicit.par_chunks_mut(block_words))
                .for_each(|((((block, out), summaries), checkpoints), explicit)| {
                    block.assemble(out, summaries, checkpoints, explicit, length);
                });
        });
        // SAFETY: the disjoint outputs partition the first `total` slots.
        // `assemble` checks that it initialized every slot of its output.
        unsafe { tape.set_len(total) };
        patches.clear();
        let needed_patches = patch_count * 2;
        if patches.capacity() < needed_patches {
            patches.reserve_exact(needed_patches);
        }
        for block in &blocks {
            patches.extend_from_slice(&block.patches);
        }
        Ok(Self {
            statics,
            checkpoints,
            explicit,
            tape,
            patches,
            last_next_pc: last[0][NEXT_PC],
        })
    }

    /// The static table, checkpoints, explicit bitmap, tape and patch list,
    /// in the order of the layout's input tables.
    pub(crate) fn tables(&self) -> [&[u64]; INPUTS] {
        [
            &self.statics,
            &self.checkpoints,
            &self.explicit,
            &self.tape,
            &self.patches,
        ]
    }

    /// Patches in the list.
    pub(crate) fn patch_count(&self) -> usize {
        self.patches.len() / 2
    }
}

/// One parallel task's pass over the segments of a block.
struct Builder<'r, 'a, T> {
    replay: &'r Replay<'a>,
    truth: &'r T,
    indices: &'r mut Indices,
    explicit: &'r mut [u64],
    /// The block's first cycle.
    first: usize,
    block: Block,
}

impl<T: CpuWords> Builder<'_, '_, T> {
    /// Replays `cycles` from the registers they read and their own RAM carry,
    /// recording the tape words after the head and every word the replay gets
    /// wrong; writes the start values of the registers read to `checkpoint`.
    fn segment(
        &mut self,
        cycles: Range<usize>,
        checkpoint: &mut [u64; CHECKPOINT_WORDS],
        scratch: &mut Vec<[u64; MAX_WORDS]>,
    ) -> Result<Summary, Declined> {
        let truth = self.truth;
        let delayed = self.replay.geometry.words == MAX_WORDS;
        if !delayed {
            if let Some(columns) = truth.base_columns(cycles.start, cycles.len()) {
                let [rs1, rs2, rd, ram, pc, inc] =
                    columns.map_err(|cycle| Declined::Truth { cycle })?;
                let words = (0..cycles.len())
                    .map(|at| [rs1[at], rs2[at], rd[at], ram[at], pc[at], inc[at], 0, 0]);
                return Ok(self.record_segment::<false>(cycles, checkpoint, words));
            }
        }
        scratch.resize(cycles.len(), [0; MAX_WORDS]);
        truth
            .fill(cycles.start, scratch)
            .map_err(|cycle| Declined::Truth { cycle })?;
        let expected = scratch.iter().copied();
        Ok(if delayed {
            self.record_segment::<true>(cycles, checkpoint, expected)
        } else {
            self.record_segment::<false>(cycles, checkpoint, expected)
        })
    }

    fn record_segment<const DELAYED: bool>(
        &mut self,
        cycles: Range<usize>,
        checkpoint: &mut [u64; CHECKPOINT_WORDS],
        expected: impl Iterator<Item = [u64; MAX_WORDS]>,
    ) -> Summary {
        let Block {
            tape,
            patches,
            head,
        } = &mut self.block;
        let (tape_before, patches_before) = (tape.len(), patches.len());
        let words = if DELAYED { MAX_WORDS } else { BASE_WORDS };
        let mut summary = Summary::default();
        let mut state = State::default();
        let mut observed = 1_u32;
        let steps = self
            .replay
            .walk::<DELAYED>(cycles, self.indices, |near, cycles, out| {
                self.truth
                    .replay_inputs(self.replay.rows, near, cycles, out, DELAYED)
            });
        for (step, expected) in steps.zip(expected) {
            let read = expected[RAM_READ];
            if summary.first_zero.is_none() {
                head.push(read);
                summary.head += 1;
            } else if read != state.carry {
                let bit = step.cycle - self.first;
                self.explicit[bit / 64] |= 1 << (bit % 64);
                tape.push(read);
            }
            if step.ram_index == 0 {
                let _ = summary.first_zero.get_or_insert(read);
                summary.last_zero = Some(read);
            }
            let Static { rs1, rs2, rd, .. } = step.fetched;
            let reads = 1_u32 << rs1 | 1 << rs2 | 1 << rd;
            if reads & !observed != 0 {
                // Every write targets rd, whose pre-value the same cycle reads.
                // A register's first read therefore gives its segment entry value.
                for (register, value) in [(rs1, expected[0]), (rs2, expected[1]), (rd, expected[2])]
                {
                    if observed >> register & 1 == 0 {
                        observed |= 1 << register;
                        checkpoint[register] = value;
                        state.registers[register] = value;
                    }
                }
            }
            let got = Replay::step(&mut state, &step, read);
            if got != expected {
                for (word, (&got, want)) in got.iter().zip(expected).enumerate().take(words) {
                    if got != want {
                        patches.extend([(step.cycle as u64) << 3 | word as u64, want]);
                    }
                }
            }
        }
        summary.tape = tape.len() - tape_before;
        summary.patches = (patches.len() - patches_before) / 2;
        summary
    }
}

impl Block {
    fn plan_tape(
        &self,
        mut tail: Option<u64>,
        summaries: &[Summary],
        checkpoints: &mut [u64],
    ) -> usize {
        let mut head = self.head.as_slice();
        let mut count = self.tape.len();
        let segments = summaries
            .iter()
            .zip(checkpoints.as_chunks_mut::<CHECKPOINT_WORDS>().0);
        for (summary, checkpoint) in segments {
            let carry = tail.or(summary.first_zero).unwrap_or(0);
            checkpoint[REGISTERS] = carry;
            tail = summary.last_zero.or(tail);
            let (reads, rest) = head.split_at(summary.head);
            head = rest;
            count += reads.iter().filter(|&&read| read != carry).count();
        }
        count
    }

    /// Writes each segment's head reads that differ from its checkpoint's
    /// carry, then its other tape words, to `out`, and marks those head reads
    /// in the block's `explicit` words.
    fn assemble(
        &self,
        (start, out): (usize, &mut [MaybeUninit<u64>]),
        summaries: &[Summary],
        checkpoints: &mut [u64],
        explicit: &mut [u64],
        length: usize,
    ) {
        if out.is_empty() {
            for checkpoint in checkpoints.as_chunks_mut::<CHECKPOINT_WORDS>().0 {
                checkpoint[REGISTERS + 1] = start as u64;
            }
            return;
        }
        let (mut head, mut tape) = (self.head.as_slice(), self.tape.as_slice());
        let mut at = 0;
        let segments = summaries
            .iter()
            .zip(checkpoints.as_chunks_mut::<CHECKPOINT_WORDS>().0);
        for (segment, (summary, checkpoint)) in segments.enumerate() {
            checkpoint[REGISTERS + 1] = (start + at) as u64;
            let carry = checkpoint[REGISTERS];
            let (reads, rest) = head.split_at(summary.head);
            head = rest;
            for (bit, &read) in (segment * length..).zip(reads) {
                if read != carry {
                    explicit[bit / 64] |= 1 << (bit % 64);
                    let _ = out[at].write(read);
                    at += 1;
                }
            }
            let (words, rest) = tape.split_at(summary.tape);
            tape = rest;
            let _ = out[at..at + words.len()].write_copy_of_slice(words);
            at += words.len();
        }
        assert_eq!(at, out.len());
    }
}

/// The expansion's device inputs and outputs, as arena byte offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Offsets {
    pub rows: u64,
    pub statics: u64,
    pub checkpoints: u64,
    pub explicit: u64,
    pub tape: u64,
    pub patches: u64,
    pub words: [u64; MAX_WORDS],
    pub index: u64,
}

/// One launch of `bjg_expand`: where its tables are and how long each is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExpandLaunch {
    pub geometry: Geometry,
    pub offsets: Offsets,
    pub statics_rows: u64,
    pub tape_len: u64,
    pub patch_count: u64,
    pub last_next_pc: u64,
}

#[cfg(test)]
/// Arena memory that the reference kernel reads and writes by byte offset.
pub(crate) trait Arena {
    fn word(&self, offset: u64, index: usize) -> u64;
    fn words(&self, offset: u64, len: usize) -> Vec<u64> {
        (0..len).map(|index| self.word(offset, index)).collect()
    }
    fn put(&mut self, offset: u64, index: usize, value: u64);
    fn put_index(&mut self, offset: u64, index: usize, value: u32);
}

#[cfg(test)]
/// The definition of `bjg_expand` on `arena`: every segment's replay from its
/// checkpoint, then the patches.
pub(crate) fn run_reference<A: Arena>(arena: &mut A, launch: &ExpandLaunch) {
    if launch.geometry.words == MAX_WORDS {
        run_reference_words::<true>(arena, launch);
    } else {
        run_reference_words::<false>(arena, launch);
    }
}

#[cfg(test)]
fn run_reference_words<const DELAYED: bool>(arena: &mut impl Arena, launch: &ExpandLaunch) {
    let geometry = &launch.geometry;
    let offsets = &launch.offsets;
    let statics = arena.words(offsets.statics, launch.statics_rows as usize * STATIC_WORDS);
    let explicit = arena.words(offsets.explicit, geometry.prefix().div_ceil(64));
    let tape = arena.words(offsets.tape, launch.tape_len as usize);
    let patches = arena.words(offsets.patches, launch.patch_count as usize * 2);
    let length = geometry.segment();
    let rows = arena.words(offsets.rows, geometry.sheets * geometry.cycles * 4);
    let mut outputs = Vec::with_capacity(geometry.cycles);
    {
        let replay = Replay {
            geometry,
            rows: HostRows(rows.as_chunks().0, geometry.cycles),
            statics: &statics,
            last_next_pc: launch.last_next_pc,
        };
        let mut indices = Indices::default();
        for segment in 0..geometry.segments() {
            let checkpoint = arena.words(offsets.checkpoints, (segment + 1) * CHECKPOINT_WORDS);
            let mut state = State::from_checkpoint(&checkpoint[segment * CHECKPOINT_WORDS..]);
            let end = ((segment + 1) * length).min(geometry.prefix());
            for step in replay.walk::<DELAYED>(segment * length..end, &mut indices, |_, _, _| None)
            {
                let cycle = step.cycle;
                let explicit = explicit[cycle / 64] >> (cycle % 64) & 1 != 0;
                let at = state.offset as usize;
                let read = if explicit {
                    tape.get(at).copied().unwrap_or(0)
                } else {
                    state.carry
                };
                let words = Replay::step(&mut state, &step, read);
                state.offset += u64::from(explicit);
                outputs.push((cycle, words, step.bytecode as u32));
            }
        }
    }
    for (cycle, words, bytecode) in outputs {
        for (word, &value) in words.iter().enumerate().take(geometry.words) {
            arena.put(offsets.words[word], cycle, value);
        }
        arena.put_index(offsets.index, cycle, bytecode);
    }
    if let Some(suffix) = geometry.suffix {
        for cycle in suffix.start..geometry.cycles {
            for (word, &value) in suffix.words.iter().enumerate().take(geometry.words) {
                arena.put(offsets.words[word], cycle, value);
            }
            arena.put_index(offsets.index, cycle, suffix.index);
        }
    }
    for &[key, value] in patches.as_chunks::<2>().0 {
        let (cycle, word) = ((key >> 3) as usize, (key & 7) as usize);
        if cycle < geometry.cycles && word < geometry.words {
            arena.put(offsets.words[word], cycle, value);
        }
    }
}
