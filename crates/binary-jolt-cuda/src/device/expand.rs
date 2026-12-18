//! Trace expansion on the proof arena: the six trace words of every cycle (eight
//! with Zicclsm's delayed words) and its bytecode index, decoded by
//! `cuda/device/expand.cu` from the resident committed rows and compact inputs.
//!
//! The words are the CPU trace's `TraceLayout` words in index order: `rs1`,
//! `rs2`, `rd_pre`, `ram_read`, `next_pc`, `Inc`, then `prev_address` and
//! `prev_ft2`. The host builds the inputs from the CPU's own words
//! ([`ExpandInput::build`]), so the device words equal them by construction:
//! every word the device rule would get wrong is in the patch list.

mod early;
mod host;
mod stream;
pub(crate) use early::EarlyPrebuildSlot;
#[cfg(feature = "test-utils")]
pub use stream::expansion_prebuild_pool_threads;
pub use stream::prime_expansion_prebuild_pool;
use stream::UploadedInputs;
pub(crate) use stream::{
    broadcast_expansion_prebuild_pool, HostScratch, PendingPrebuild, Prebuilt, ProgramStatics,
    RamDigest, ReadPortScratch, StreamInputs,
};
#[cfg(test)]
mod tests;

use std::error::Error;
use std::iter;
use std::mem::size_of;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use crate::device::replay::session::ResidentReplayInputs;
use binary_jolt_arith::bytecode::{variant_code, BytecodeRow};
use binary_jolt_arith::{BitsRow, FamilyKind, Layout};
use binary_jolt_kernels::source::trace::exit_code;
use binary_jolt_prover::plane::{
    BinaryJoltWitness, BinaryWitnessView, CycleReader, DigitWord, TraceWords, WitnessReader,
};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::{HashSuite, SuiteHasher};
use jolt_field::F128;
use rayon::prelude::*;

#[cfg(test)]
pub(crate) use host::{run_reference, Arena};
pub(crate) use host::{
    static_table, ConstantSuffix, CpuWords, ExpandInput, ExpandLaunch, ExpandScratch, Geometry,
    HostRows, Indices, Limits, Offsets, BASE_WORDS, CHECKPOINT_WORDS, INPUTS, MAX_CHUNKS,
    MAX_WORDS, SEGMENT, STATIC_WORDS,
};

use crate::backend::ResidentOuterLayout;
use crate::device::budget::{BITZ_FRONT, COMMIT, OUTER, REDUCE_CYCLES};
use crate::device::context::ProofContext;
use crate::device::error::GpuError;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::unlinked;
use crate::device::ffi::{Handle, Status};
use crate::device::plan::{ArenaPlan, PlanError, TableId};
use crate::device::schedule::ram::{RamTrace, MAX_POINT_BITS};
use crate::device::schedule::router_slots::CrossingInput;
use crate::device::table::DeviceTable;
use crate::device::whir::{self, RowsClaim, WhirWorkspace};
use crate::device::{OpError, Shape};

/// Warps per block of `binary_jolt_expand`; each warp expands one segment.
const EXPAND_WARPS: usize = 8;
/// Threads per block of `binary_jolt_expand_patches`.
const PATCH_THREADS: usize = 256;

/// The inputs a shape reserves for trace expansion. Inputs larger than these
/// keep the CPU's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpandCapacity {
    /// Whether the trace has Zicclsm's two delayed words, so eight words
    /// rather than six.
    pub zicclsm: bool,
    /// Rows of the program's bytecode table.
    pub bytecode_rows: usize,
    /// RAM reads that differ from the carried word-0 value.
    pub tape: usize,
    /// Words that the device rule gets wrong.
    pub patches: usize,
}

impl ExpandCapacity {
    /// The default capacity of a `2^log_t`-cycle trace: a tape of a quarter of
    /// the cycles and one patch per 4,096 cycles (at least 64).
    pub fn for_trace(log_t: u32, zicclsm: bool, bytecode_rows: usize) -> Self {
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        Self {
            zicclsm,
            bytecode_rows,
            tape: cycles / 4,
            patches: (cycles >> 12).max(64),
        }
    }

    /// Upper bound on `(tape_words, patches)` for a canonical trace of `cycles`
    /// cycles with `admitted_rows` real rows and no unmodelled pair-register
    /// writes (`GfMultiply`).
    pub(crate) fn canonical_counts(
        cycles: usize,
        admitted_rows: usize,
        terminal: bool,
    ) -> (usize, usize) {
        let padded = admitted_rows < cycles;
        // Each real cycle can add one tape word when its RAM read differs from
        // the carried word-0 value, and the first padding cycle can add one to
        // reset the carry. Only the last real cycle before nonterminal padding
        // can differ from the next fetched PC.
        (
            admitted_rows.saturating_add(usize::from(padded)),
            usize::from(padded && !terminal && admitted_rows != 0),
        )
    }

    /// Descriptor-only capacity bound for one cut when the witness is not
    /// available at plan time.
    ///
    /// Every non-`GfMultiply` instruction of mask 63 plus Xbigint updates at
    /// most `registers[rd] ^= inc` (port calls mutate RAM only) and matches
    /// `Replay::step` on all six or eight expanded words (`ram_read` via tape
    /// and carry, `inc`, Zicclsm `prev_address`/`prev_ft2`, and interior
    /// `next_pc`), so only the nonterminal padding seam can emit a `next_pc`
    /// patch (`<= 1`). Each `GfMultiply` writes `rd + 1` outside `Replay::step`,
    /// which stays stale until the next `SEGMENT` checkpoint (`<= 3 * (segment - 1)`
    /// register patches per record, capped at `3 * cycles`).
    pub fn for_descriptor(families: &FamilyDescriptor, bytecode_rows: usize) -> Self {
        let log_t = u32::try_from(families.log_T()).unwrap_or(u32::MAX);
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        let (tape, _) = Self::canonical_counts(cycles, cycles, false);
        let (_, padding_patches) = Self::canonical_counts(cycles, cycles.saturating_sub(1), false);
        let segment = SEGMENT.min(cycles);
        let per_gf = 3_usize.saturating_mul(segment.saturating_sub(1));
        let max_register_patches = 3_usize.saturating_mul(cycles);
        let gf_records = families
            .binary()
            .iter()
            .filter(|family| family.kind == FamilyKind::GfMultiply.code())
            .fold(0_usize, |sum, family| {
                sum.saturating_add(1_usize.checked_shl(family.n).unwrap_or(usize::MAX))
            });
        let gf_patches = gf_records.saturating_mul(per_gf).min(max_register_patches);
        Self {
            zicclsm: families.layout().configuration().zicclsm(),
            bytecode_rows,
            tape,
            patches: padding_patches.saturating_add(gf_patches),
        }
    }

    /// Descriptor-only capacity bound covering every cut in a continuation stream.
    pub fn for_stream_descriptors(
        log_t: u32,
        zicclsm: bool,
        bytecode_rows: usize,
        cuts: &[&FamilyDescriptor],
    ) -> Self {
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        let (tape, _) = Self::canonical_counts(cycles, cycles, false);
        let (_, patches) = Self::canonical_counts(cycles, cycles.saturating_sub(1), false);
        let base = Self {
            zicclsm,
            bytecode_rows,
            tape,
            patches,
        };
        cuts.iter().fold(base, |acc, cut| {
            acc.covering(Self::for_descriptor(cut, bytecode_rows))
        })
    }

    #[cfg(test)]
    pub(crate) fn for_continuation_fixture(
        log_t: u32,
        zicclsm: bool,
        bytecode_rows: usize,
    ) -> Self {
        Self::for_stream_descriptors(log_t, zicclsm, bytecode_rows, &[])
    }

    /// The trace words per cycle.
    pub fn words(self) -> usize {
        if self.zicclsm {
            MAX_WORDS
        } else {
            BASE_WORDS
        }
    }

    /// Bytes of the expansion's packed static instruction table.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn static_bytes(self) -> Option<usize> {
        self.bytecode_rows
            .checked_mul(STATIC_WORDS * size_of::<u64>())
    }

    /// This capacity with the tape and patches raised to cover `used`.
    #[must_use]
    pub fn covering(self, used: Self) -> Self {
        Self {
            tape: self.tape.max(used.tape),
            patches: self.patches.max(used.patches),
            ..self
        }
    }

    /// Whether inputs of the lengths `used` fit this capacity.
    pub fn holds(self, used: Self) -> bool {
        self.zicclsm == used.zicclsm
            && self.bytecode_rows >= used.bytecode_rows
            && self.tape >= used.tape
            && self.patches >= used.patches
    }

    /// Measures the compact input lengths of a host witness. A planner raises its
    /// default capacity to them, since the lengths depend on the trace.
    pub fn of_witness(witness: &BinaryJoltWitness) -> Result<Self, Box<dyn Error + Send + Sync>> {
        match witness.reader() {
            WitnessReader::Narrow(reader) => Self::measure(&reader),
            WitnessReader::Wide(reader) => Self::measure(&reader),
        }
    }

    /// Measures the actual compact input lengths recorded by the expansion builder.
    pub fn measure<D: DigitWord>(
        reader: &CycleReader<'_, D>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let view = reader.common();
        let rows = view.bits()?;
        let mut geometry = Geometry::new(view.layout(), view.cycle_count(), rows.len())?;
        let bytecode = view.bytecode().rows();
        geometry.suffix = ConstantSuffix::of_reader(reader, geometry.cycles);
        let input = ExpandInput::build(
            &geometry,
            HostRows(rows, geometry.cycles),
            static_table(bytecode)?,
            reader,
            Limits {
                tape: usize::MAX,
                patches: usize::MAX,
            },
        )?;
        Ok(Self {
            zicclsm: view.layout().configuration().zicclsm(),
            bytecode_rows: bytecode.len(),
            tape: input.tape.len(),
            patches: input.patch_count(),
        })
    }

    /// The most `u64` words of the static table, checkpoints, explicit
    /// bitmap, tape and patch list that an input of `cycles` cycles may hold.
    fn item_lens(self, cycles: usize) -> Option<[usize; INPUTS]> {
        let segments = cycles.div_ceil(SEGMENT.min(cycles).max(1));
        Some([
            self.bytecode_rows.checked_mul(STATIC_WORDS)?,
            segments.checked_mul(CHECKPOINT_WORDS)?,
            cycles.div_ceil(64),
            self.tape,
            self.patches.checked_mul(2)?,
        ])
    }

    /// The allocated lengths of the input tables: [`Self::item_lens`], with
    /// at least one word each so that every table has a placement.
    fn input_lens(self, cycles: usize) -> Option<[usize; INPUTS]> {
        Some(self.item_lens(cycles)?.map(|len| len.max(1)))
    }
}

impl ConstantSuffix {
    pub(crate) fn of_reader<D: DigitWord>(
        reader: &CycleReader<'_, D>,
        cycles: usize,
    ) -> Option<Self> {
        // The two Zicclsm sources look back one and two cycles.
        let start = (reader.constant_tail()? + 2).max(4).next_power_of_two();
        (start < cycles).then_some(())?;
        Some(Self {
            start,
            index: u32::try_from(reader.bytecode_index(start)?).ok()?,
            words: trace_words(reader, start)?,
        })
    }
}

// The expansion's word order is the trace's `TraceLayout` numbering.
const _: () = assert!(size_of::<TraceWords>() == MAX_WORDS * size_of::<u64>());

impl<D: DigitWord> CpuWords for CycleReader<'_, D> {
    fn canonical_rows(&self, rows: &[BitsRow]) -> bool {
        self.canonical_trace_inputs(rows).is_some()
    }

    fn fill(&self, first: usize, out: &mut [[u64; MAX_WORDS]]) -> Result<(), usize> {
        self.trace_words_into(first, out)
    }

    fn base_columns(
        &self,
        first: usize,
        len: usize,
    ) -> Option<Result<[&[u64]; BASE_WORDS], usize>> {
        Some(self.trace_base_columns(first, len))
    }

    fn replay_inputs(
        &self,
        rows: HostRows<'_>,
        near: &Range<usize>,
        cycles: &Range<usize>,
        out: &mut Indices,
        delayed: bool,
    ) -> Option<&[u64]> {
        let (digits, packed, incs) = self.canonical_trace_inputs(rows.0)?;
        let digits = digits.get(near.clone())?;
        let incs = incs.get(cycles.clone())?;
        let fields = packed.fields();
        let decode = |field, out: &mut Vec<u64>| {
            out.clear();
            out.extend(digits.iter().map(|&digit| packed.read(field, digit)));
        };
        decode(fields.bytecode_index(), &mut out.bytecode);
        decode(fields.ram_index(), &mut out.ram);
        if delayed {
            decode(fields.position(), &mut out.pos);
        }
        Some(incs)
    }
}

fn trace_words<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    cycle: usize,
) -> Option<[u64; MAX_WORDS]> {
    let mut words = [[0; MAX_WORDS]];
    reader.fill(cycle, &mut words).ok()?;
    Some(words[0])
}

/// The expansion's tables in a [`Shape`]'s plan. The inputs are
/// live during expansion, before BitZ or the outer rounds read the trace. The
/// words and index stay resident through REDUCE_CYCLES.
#[derive(Clone, Debug)]
pub(crate) struct ExpandLayout {
    capacity: ExpandCapacity,
    cycles: usize,
    /// The static table, checkpoints, explicit bitmap, tape and patch list.
    pub(super) inputs: [TableId<u64>; INPUTS],
    pub(super) updates: Option<TableId<u64>>,
    staged_at_commit: bool,
    words: Vec<TableId<u64>>,
    index: TableId<u32>,
    outer: Arc<ResidentOuterLayout>,
    #[cfg(any(test, feature = "test-utils"))]
    bytes: u64,
    upload_bytes: usize,
}

impl ExpandLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: u32,
        capacity: ExpandCapacity,
    ) -> Result<Self, PlanError> {
        let cycles = 1_usize.checked_shl(log_t).ok_or(PlanError::Overflow)?;
        let lens = capacity.input_lens(cycles).ok_or(PlanError::Overflow)?;
        let upload_bytes = lens
            .into_iter()
            .max()
            .and_then(|len| len.checked_mul(size_of::<u64>()))
            .ok_or(PlanError::Overflow)?;
        let start = if shape.has_bitz_layouts() {
            BITZ_FRONT
        } else {
            OUTER
        };
        let stream = shape.requires_device();
        // Streams with records give record-free variants separate late scratch.
        let end = if shape.requires_device() {
            start
        } else {
            OUTER
        };
        let input_start = if stream { COMMIT } else { start };
        let [statics, checkpoints, explicit, tape, patches] = std::array::from_fn(|index| {
            let live = if stream && index < 2 {
                0..=u32::MAX
            } else {
                input_start..=end
            };
            shape.table::<u64>(lens[index], live)
        });
        let inputs = [statics?, checkpoints?, explicit?, tape?, patches?];
        let updates = stream
            .then(|| shape.table(lens[1], input_start..=end))
            .transpose()?;
        let resident = start..=REDUCE_CYCLES;
        let words = (0..capacity.words())
            .map(|_| shape.table::<u64>(cycles, resident.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let index = shape.table::<u32>(cycles, resident)?;
        let outer = ResidentOuterLayout::declare(shape, capacity.bytecode_rows)?;
        let elements =
            lens.iter().sum::<usize>() + capacity.words() * cycles + usize::from(stream) * lens[1];
        let _bytes = (elements as u64)
            .checked_mul(size_of::<u64>() as u64)
            .and_then(|bytes| bytes.checked_add(cycles as u64 * size_of::<u32>() as u64))
            .and_then(|bytes| bytes.checked_add(outer.bytes()))
            .ok_or(PlanError::Overflow)?;
        Ok(Self {
            capacity,
            cycles,
            inputs,
            updates,
            staged_at_commit: stream,
            words,
            index,
            outer: Arc::new(outer),
            #[cfg(any(test, feature = "test-utils"))]
            bytes: _bytes,
            upload_bytes,
        })
    }

    pub(crate) fn declare_late_scratch(mut self, shape: &mut Shape) -> Result<Self, PlanError> {
        let lens = self
            .capacity
            .input_lens(self.cycles)
            .ok_or(PlanError::Overflow)?;
        for (id, len) in self.inputs.iter_mut().zip(lens).skip(2) {
            *id = shape.table(len, OUTER..=OUTER)?;
        }
        self.updates = Some(shape.table(lens[1], OUTER..=OUTER)?);
        self.staged_at_commit = false;
        Ok(self)
    }

    pub(crate) fn can_stage_at_commit(&self) -> bool {
        self.staged_at_commit
    }

    /// The bytes of every expansion table.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.upload_bytes
    }

    pub(crate) fn outer(&self) -> &ResidentOuterLayout {
        &self.outer
    }

    /// The bytes of the words and index, which stay resident.
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.cycles as u64 * (self.capacity.words() * size_of::<u64>() + size_of::<u32>()) as u64
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> ExpandCapacity {
        self.capacity
    }

    /// Whether `geometry` is the trace extent and word count of this layout.
    fn admits(&self, geometry: &Geometry) -> bool {
        geometry.cycles == self.cycles && geometry.words == self.capacity.words()
    }

    /// The tape words and patches that [`ExpandInput::build`] may collect for
    /// `geometry` and a program of `bytecode_rows` rows, or `None` when this
    /// layout refuses the trace before any input is built. Every input must
    /// also fit one pinned upload of `upload_bytes` bytes.
    pub(crate) fn limits(
        &self,
        geometry: &Geometry,
        bytecode_rows: usize,
        upload_bytes: usize,
    ) -> Option<Limits> {
        let slot = upload_bytes / size_of::<u64>();
        let [_, checkpoints, explicit, ..] = self.capacity.item_lens(geometry.prefix())?;
        let statics = bytecode_rows.checked_mul(STATIC_WORDS)?;
        let fixed = [statics, checkpoints, explicit]
            .into_iter()
            .all(|len| len <= slot);
        if !self.admits(geometry) || bytecode_rows > self.capacity.bytecode_rows || !fixed {
            return None;
        }
        Some(Limits {
            tape: self.capacity.tape.min(slot),
            patches: self.capacity.patches.min(slot / 2),
        })
    }

    /// The launch of `input` on `plan`, whose committed rows start at arena
    /// byte `rows`, or `None` when the input does not fit this layout.
    pub(crate) fn launch(
        &self,
        plan: &ArenaPlan,
        rows: u64,
        geometry: Geometry,
        input: &ExpandInput,
    ) -> Option<ExpandLaunch> {
        // The declared item counts bound the input, not the padded allocations.
        let [_, checkpoints, explicit, ..] = self.capacity.item_lens(self.cycles)?;
        let used = ExpandCapacity {
            zicclsm: geometry.words == MAX_WORDS,
            bytecode_rows: input.statics.len().div_ceil(STATIC_WORDS),
            tape: input.tape.len(),
            patches: input.patches.len().div_ceil(2),
        };
        let fits = self.capacity.holds(used)
            && input.checkpoints.len() <= checkpoints
            && input.explicit.len() <= explicit;
        if !self.admits(&geometry) || !fits {
            return None;
        }
        let offset = |plan_id: u64, index: usize| {
            (plan_id == plan.id).then(|| plan.tables.get(index).map(|table| table.offset))?
        };
        let [statics, checkpoints, explicit, tape, patches] =
            self.inputs.map(|id| offset(id.plan, id.index));
        let mut words = [0; MAX_WORDS];
        for (word, id) in words.iter_mut().zip(&self.words) {
            *word = offset(id.plan, id.index)?;
        }
        Some(ExpandLaunch {
            offsets: Offsets {
                rows,
                statics: statics?,
                checkpoints: checkpoints?,
                explicit: explicit?,
                tape: tape?,
                patches: patches?,
                words,
                index: offset(self.index.plan, self.index.index)?,
            },
            statics_rows: (input.statics.len() / STATIC_WORDS) as u64,
            tape_len: input.tape.len() as u64,
            patch_count: input.patch_count() as u64,
            last_next_pc: input.last_next_pc,
            geometry,
        })
    }
}

/// `ExpandArgs` in `cuda/device/expand.cu`, with device pointers as addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpandArgs {
    pub rows: u64,
    pub statics: u64,
    pub checkpoints: u64,
    pub explicit: u64,
    pub tape: u64,
    pub patches: u64,
    pub words: [u64; MAX_WORDS],
    pub index: u64,
    pub ram_trace: u64,
    pub cycles: u64,
    pub statics_rows: u64,
    pub tape_len: u64,
    pub patch_count: u64,
    pub last_next_pc: u64,
    pub segment: u32,
    pub word_count: u32,
    pub bytecode_chunks: u32,
    pub ram_chunks: u32,
    pub bytecode: [u32; MAX_CHUNKS],
    pub ram: [u32; MAX_CHUNKS],
    pub pos: [u32; 2],
    pub blocks: u32,
    pub patch_blocks: u32,
    pub prefix: u64,
    pub suffix_words: [u64; MAX_WORDS],
    pub suffix_index: u32,
    suffix_pad: u32,
    checkpoint_updates: u64,
}

const _: () = assert!(size_of::<ExpandArgs>() == 384);

impl ExpandLaunch {
    /// The kernel arguments with the arena at device address `base`.
    pub(crate) fn args(&self, base: u64) -> Option<ExpandArgs> {
        let geometry = &self.geometry;
        let at = |offset: u64| base.checked_add(offset);
        let offsets = &self.offsets;
        let mut words = [0; MAX_WORDS];
        for (word, &offset) in words.iter_mut().zip(&offsets.words).take(geometry.words) {
            *word = at(offset)?;
        }
        let chunks = |packed: &[u32]| {
            let mut table = [0; MAX_CHUNKS];
            table.get_mut(..packed.len())?.copy_from_slice(packed);
            Some(table)
        };
        let segments = geometry.segments();
        Some(ExpandArgs {
            rows: at(offsets.rows)?,
            statics: at(offsets.statics)?,
            checkpoints: at(offsets.checkpoints)?,
            explicit: at(offsets.explicit)?,
            tape: at(offsets.tape)?,
            patches: at(offsets.patches)?,
            words,
            index: at(offsets.index)?,
            ram_trace: 0,
            cycles: geometry.cycles as u64,
            statics_rows: self.statics_rows,
            tape_len: self.tape_len,
            patch_count: self.patch_count,
            last_next_pc: self.last_next_pc,
            segment: u32::try_from(geometry.segment()).ok()?,
            word_count: geometry.words as u32,
            bytecode_chunks: geometry.bytecode.len() as u32,
            ram_chunks: geometry.ram.len() as u32,
            bytecode: chunks(&geometry.bytecode)?,
            ram: chunks(&geometry.ram)?,
            pos: geometry.pos,
            blocks: u32::try_from(segments.div_ceil(EXPAND_WARPS)).ok()?,
            patch_blocks: u32::try_from((self.patch_count as usize).div_ceil(PATCH_THREADS))
                .ok()?,
            prefix: geometry.prefix() as u64,
            suffix_words: geometry
                .suffix
                .map_or([0; MAX_WORDS], |suffix| suffix.words),
            suffix_index: geometry.suffix.map_or(0, |suffix| suffix.index),
            suffix_pad: 0,
            checkpoint_updates: 0,
        })
    }
}

/// The expanded trace, resident in the arena until an opening or a later proof
/// may reuse its memory.
///
/// Folded WHIR kernels may write that memory, so no handle to these tables
/// leaves the session: the type is not `Clone` and only
/// [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace)
/// lends it, under the lock that every folded opening of the session's context
/// takes before it releases them.
#[derive(Debug)]
pub struct ExpandedTrace {
    /// The trace words in `TraceLayout` order, one entry per cycle.
    words: Vec<DeviceTable<u64>>,
    /// The bytecode index of each cycle.
    index: DeviceTable<u32>,
    ram_trace: Option<RamTrace>,
    /// The committed rows and bytecode table the expansion read.
    rows: Option<TraceRows>,
    proof: Option<ProofScope>,
    pub(crate) replay_classes: Option<DeviceTable<u8>>,
    pub(crate) integer_records: Option<DeviceTable<F128>>,
    pub(crate) crossing_input: Mutex<Option<CrossingInput>>,
    constant_suffix: Option<ConstantSuffix>,
}

/// What an [`ExpandedTrace`] was expanded from: the staged committed rows,
/// whose first `native` rows are the trace's sheet-major rows, and the
/// bytecode table its index points into.
#[derive(Debug)]
pub(crate) struct TraceRows {
    pub(crate) stream: Option<Arc<StreamInputs>>,
    pub(crate) native: usize,
    pub(crate) origin: TraceOrigin,
    pub(crate) claim: RowsClaim,
}

/// Bytecode rows that one task of [`TraceOrigin::new`] hashes.
const ORIGIN_CHUNK: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TraceOrigin {
    pub(crate) layout: Layout,
    pub(crate) bytecode: [u8; 32],
}

impl TraceOrigin {
    /// Binds the layout and every bytecode value that expansion or the router reads.
    pub(crate) fn new(layout: &Layout, rows: &[BytecodeRow]) -> Self {
        let digests: Vec<[u8; 32]> = rows
            .par_chunks(ORIGIN_CHUNK)
            .map(|rows| {
                let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
                for row in rows {
                    let words = bytecode_words(row).map(u64::to_le_bytes);
                    hash.update(words.as_flattened());
                    hash.update([
                        row.rs1,
                        row.rs2,
                        row.rd,
                        variant_code(row.variant),
                        exit_code(row),
                    ]);
                }
                hash.finalize()
            })
            .collect();
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        hash.update(digests.as_flattened());
        Self {
            layout: layout.clone(),
            bytecode: hash.finalize(),
        }
    }
}

/// The four static words in `TraceLayout` order.
pub(crate) fn bytecode_words(row: &BytecodeRow) -> [u64; 4] {
    [row.imm, row.fall_through_pc, row.pc_plus_imm, row.pc]
}

impl ExpandedTrace {
    /// Retain the trace that produced the replay receipt under the same
    /// workspace claim as the committed rows.
    pub(crate) fn from_replay(
        replay: ResidentReplayInputs,
        replay_classes: Option<DeviceTable<u8>>,
        witness: BinaryWitnessView<'_>,
        stream: Option<&Arc<StreamInputs>>,
        claim: RowsClaim,
    ) -> Result<Self, GpuError> {
        let layout = witness.layout();
        let bytecode = witness.bytecode().rows();
        let origin = match stream {
            Some(cache) => cache.origin(layout, bytecode)?,
            None => TraceOrigin::new(layout, bytecode),
        };
        let native = witness.bits().map_err(|_| OpError::ForeignTable)?.len();
        Ok(Self {
            words: replay
                .words
                .into_iter()
                .map(DeviceTable::into_read_only)
                .collect(),
            index: replay.index.into_read_only(),
            ram_trace: Some(replay.ram),
            rows: Some(TraceRows {
                stream: stream.cloned(),
                native,
                origin,
                claim,
            }),
            proof: Some(replay.proof),
            replay_classes,
            integer_records: None,
            crossing_input: Mutex::default(),
            constant_suffix: None,
        })
    }

    /// Associates a session's expansion with the proof that produced it.
    pub(crate) fn bind_proof(mut self, proof: ProofScope) -> Self {
        self.proof = Some(proof);
        self
    }

    pub(crate) fn belongs_to_proof(&self, proof: ProofScope) -> bool {
        self.proof == Some(proof)
    }

    /// The trace words, for a reader under the session's lock.
    pub(crate) fn words(&self) -> &[DeviceTable<u64>] {
        &self.words
    }

    /// The bytecode index, for a reader under the session's lock.
    pub(crate) fn index(&self) -> &DeviceTable<u32> {
        &self.index
    }

    /// The rows and bytecode table the expansion read.
    pub(crate) fn rows(&self) -> Option<&TraceRows> {
        self.rows.as_ref()
    }

    pub(crate) fn constant_suffix(&self) -> Option<usize> {
        self.constant_suffix.map(|suffix| suffix.start)
    }

    pub(crate) fn repeated_inputs(&self) -> Option<ConstantSuffix> {
        self.constant_suffix
    }

    /// Whether this trace is the last holder of the workspace's rows claim.
    pub(crate) fn can_release_rows(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.rows
            .as_ref()
            .is_some_and(|rows| rows.claim.is_last_share(workspace))
    }

    /// The shared RAM batch input, when the shape declared a native RAM batch.
    pub(crate) fn ram_trace(&self) -> Option<&RamTrace> {
        self.ram_trace.as_ref()
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "test-utils")))]
impl ExpandedTrace {
    #[cfg(feature = "test-utils")]
    pub(crate) fn with_fixture_rows(
        mut self,
        layout: &Layout,
        native: usize,
        claim: RowsClaim,
    ) -> Self {
        self.rows = Some(TraceRows {
            stream: None,
            native,
            origin: TraceOrigin::new(layout, &[]),
            claim,
        });
        self
    }

    /// A trace over tables a device test uploaded itself.
    pub(crate) fn from_tables(words: Vec<DeviceTable<u64>>, index: DeviceTable<u32>) -> Self {
        Self {
            words,
            index,
            ram_trace: None,
            rows: None,
            proof: None,
            replay_classes: None,
            integer_records: None,
            crossing_input: Mutex::default(),
            constant_suffix: None,
        }
    }
}

#[cfg(all(test, not(feature = "cuda")))]
impl ExpandLayout {
    /// Leases the resident tables without expanding into them, for tests of the
    /// trace's lifetime.
    pub(crate) fn lease(&self, ctx: &ProofContext) -> Result<ExpandedTrace, GpuError> {
        let words = self.words.iter().map(|&id| ctx.reserve(id, self.cycles));
        Ok(ExpandedTrace {
            words: words.collect::<Result<_, _>>()?,
            index: ctx.reserve(self.index, self.cycles)?,
            ram_trace: None,
            rows: None,
            proof: None,
            replay_classes: None,
            integer_records: None,
            crossing_input: Mutex::default(),
            constant_suffix: None,
        })
    }
}

#[cfg(all(test, not(feature = "cuda")))]
impl ExpandedTrace {
    /// The first and one-past-last arena bytes of the words and index, on a
    /// device whose arena starts at address zero.
    pub(crate) fn span(&self) -> (u64, u64) {
        let index = self.index.lease.address();
        let words = self.words.iter().map(|table| {
            let start = table.lease.address();
            (start, start + 8 * table.len())
        });
        let (start, end) = words.fold((index, index + 4 * self.index.len()), |a, b| {
            (a.0.min(b.0), a.1.max(b.1))
        });
        (start as u64, end as u64)
    }
}

/// What [`expand`] reads from the witness.
pub(crate) struct ExpandSource<'a, T> {
    pub layout: &'a Layout,
    pub bytecode: &'a [BytecodeRow],
    /// The trace's native sheet-major rows, which begin the staged rows.
    pub rows: &'a [BitsRow],
    /// The claim on the staged rows, including any family growth sheets.
    pub claim: RowsClaim,
    pub cycles: usize,
    /// Optional packed output shared by the native RAM batches.
    pub ram_trace: Option<TableId<F128>>,
    /// The CPU's words, in [`ExpandedTrace`] word order.
    pub truth: &'a T,
    /// The producer's constant suffix, with the two shifted words accounted for.
    pub suffix: Option<ConstantSuffix>,
}

/// Expands the trace into `layout`'s tables, or returns `None` and leaves the
/// device untouched when the plan, the rows or the inputs do not fit.
pub(crate) fn expand<T: CpuWords>(
    ctx: &ProofContext,
    layout: &ExpandLayout,
    source: ExpandSource<'_, T>,
    stream: Option<&Arc<StreamInputs>>,
) -> Result<Option<ExpandedTrace>, GpuError> {
    let plan = &ctx.device().plan;
    let Some(rows) = whir::rows_offset(plan, source.claim.rows()) else {
        return Ok(None);
    };
    if !source.claim.belongs_to(ctx.whir_workspace()) || source.claim.rows() < source.rows.len() {
        return Ok(None);
    }
    let Ok(mut geometry) = Geometry::new(source.layout, source.cycles, source.rows.len()) else {
        return Ok(None);
    };
    geometry.suffix = source.suffix.filter(|suffix| {
        suffix.start.is_power_of_two()
            && suffix.start < source.cycles
            && (suffix.index as usize) < source.bytecode.len()
    });
    // Refuse the shape, the program size and the upload size before building
    // any input, and bound the tape and patches while building them.
    let Some(limits) = layout.limits(&geometry, source.bytecode.len(), plan.upload_bytes()) else {
        return Ok(None);
    };
    let origin = match stream {
        Some(cache) => cache.origin(source.layout, source.bytecode)?,
        None => TraceOrigin::new(source.layout, source.bytecode),
    };
    let prebuilt = stream.and_then(|cache| {
        let matched = cache.take_prebuilt(source.rows, source.truth, &origin, &geometry, limits);
        if matched.is_none() {
            cache.release_staged(ctx);
        }
        matched
    });
    let hit = prebuilt.is_some();
    let build = || {
        let _span = tracing::info_span!("cuda.trace.expand.build").entered();
        let statics = stream.and_then(|cache| cache.take_statics()).map_or_else(
            || {
                tracing::info_span!("cuda.trace.expand.build.statics")
                    .in_scope(|| static_table(source.bytecode))
            },
            Ok,
        );
        statics.and_then(|statics| {
            let host = HostRows(source.rows, geometry.cycles);
            let scratch =
                stream.map_or_else(ExpandScratch::default, |cache| cache.take_expand_scratch());
            ExpandInput::build_reusing(&geometry, host, statics, source.truth, limits, scratch)
        })
    };
    let (input, mut staged) = if let Some(built) = prebuilt {
        (built.input, built.staged)
    } else {
        let Ok(input) = build() else {
            return Ok(None);
        };
        (input, None)
    };
    let Some(launch) = layout.launch(plan, rows, geometry, &input) else {
        drop(staged);
        return Ok(None);
    };
    let values = input.tables();
    let largest = values.iter().map(|values| values.len()).max().unwrap_or(0);
    if largest.saturating_mul(size_of::<u64>()) > plan.upload_bytes() {
        drop(staged);
        return Ok(None);
    }
    let base = ctx.device().arena.addr() as u64;
    let Some(mut args) = launch.args(base) else {
        drop(staged);
        return Ok(None);
    };

    let ram_bits = source.layout.log_K_ram();
    let ram_trace = source
        .ram_trace
        .filter(|_| (1..=MAX_POINT_BITS).contains(&ram_bits) && layout.cycles >= 2)
        .map(|id| ctx.reserve(id, layout.cycles / 2))
        .transpose()?;
    if let Some(trace) = &ram_trace {
        args.ram_trace = trace.device_mut() as u64;
    }
    let mut checkpoints = stream.map(|cache| {
        cache
            .checkpoints
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    });
    let reused = staged.take_if(|staged| {
        staged.ctx.same_context(ctx)
            && staged.inputs == layout.inputs
            && staged.updates == layout.updates
            && checkpoints
                .as_deref()
                .is_some_and(|prior| prior.generation == staged.checkpoint_generation)
    });
    drop(staged);
    let (inputs, words, index) = {
        let uploaded = match reused {
            Some(staged) => UploadedInputs {
                tables: staged.tables,
                checkpoint_updates: staged.checkpoint_updates,
            },
            None => stream::upload_inputs(
                ctx,
                layout,
                &input,
                stream,
                checkpoints.as_deref().map(|prior| prior.words.as_slice()),
                hit,
            )?,
        };
        args.checkpoint_updates = uploaded.checkpoint_updates;
        let words = layout
            .words
            .iter()
            .map(|&id| ctx.reserve(id, layout.cycles))
            .collect::<Result<Vec<_>, _>>()?;
        let index = ctx.reserve(layout.index, layout.cycles)?;
        (uploaded.tables, words, index)
    };
    {
        let _span = tracing::info_span!("cuda.trace.expand.run").entered();
        let leases = inputs
            .iter()
            .map(|table| &table.lease)
            .chain(words.iter().map(|table| &table.lease))
            .chain(iter::once(&index.lease))
            .chain(ram_trace.as_ref().map(|table| &table.lease));
        ctx.launch_leases("bjg_expand", leases, |stream| {
            // SAFETY: every address in `args` lies in a table leased above or in
            // the resident committed rows. `launch_leases` orders compute after
            // all input DMAs and records compute uses on every lease.
            unsafe { bjg_expand(&raw const args, stream) }
        })?;
    }
    drop(inputs);
    let recycled_checkpoints = if let Some(previous) = checkpoints.as_deref_mut() {
        previous.generation += 1;
        std::mem::replace(&mut previous.words, input.checkpoints)
    } else {
        input.checkpoints
    };
    if let Some(cache) = stream {
        cache.return_statics(input.statics);
        cache.return_expand_scratch(ExpandScratch {
            checkpoints: recycled_checkpoints,
            explicit: input.explicit,
            tape: input.tape,
            patches: input.patches,
        });
    }
    Ok(Some(ExpandedTrace {
        words: words.into_iter().map(DeviceTable::into_read_only).collect(),
        index: index.into_read_only(),
        ram_trace: ram_trace
            .map(|trace| RamTrace::from_expansion(trace, ram_bits, layout.cycles.ilog2() as usize)),
        rows: Some(TraceRows {
            stream: stream.cloned(),
            native: source.rows.len(),
            origin,
            claim: source.claim,
        }),
        proof: None,
        replay_classes: None,
        integer_records: None,
        crossing_input: Mutex::default(),
        constant_suffix: launch.geometry.suffix,
    }))
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{ExpandArgs, Handle, Status};
    extern "C" {
        // `cuda/device/expand.cu`.
        #[link_name = "bjg_expand"]
        pub(super) fn bjg_expand(args: *const ExpandArgs, stream: Handle) -> Status;
    }
}

/// Launches the expansion and its patch grid on `stream`.
///
/// # Safety
/// `args` must point to arguments whose addresses lie in the arena.
#[cfg(feature = "cuda")]
unsafe fn bjg_expand(args: *const ExpandArgs, stream: Handle) -> Status {
    crate::device::telemetry::called("bjg_expand");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_expand(args, stream) }
}

#[cfg(not(feature = "cuda"))]
unsafe fn bjg_expand(_: *const ExpandArgs, _: Handle) -> Status {
    unlinked()
}
