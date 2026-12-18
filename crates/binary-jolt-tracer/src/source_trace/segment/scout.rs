use std::{
    collections::HashSet,
    mem,
    sync::{Arc, Mutex, Weak},
};

#[cfg(feature = "transpile-experimental")]
use crate::transpile::{NativeSegmentProgram, TranspiledProgram};
use crate::BinaryJoltProgram;
use binary_jolt_arith::{family::capacity::RecordType, Bytecode};
use binary_jolt_isa::{DecodeMode, PortCall, PortWords, SourceTraceError};
use common::{
    constants::RAM_START_ADDRESS, jolt_device::JoltDevice, protected_words::ProtectedWords,
};
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs};
use jolt_riscv::SourceInstruction;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSlice,
    ParallelSliceMut,
};
use tracing::trace_span;

use super::super::{
    port_scratch, DecodedInstruction, ScoutInput, SourceExecution, SourceProgram,
    SourceTracerBackend,
};
use super::ram_version::{DirtyPages, RamVersion, PAGE_WORDS};
use super::{
    Census, Checkpoint, Fragment, RecordDomains, Segment, SegmentData, SegmentError, SEGMENT_ROWS,
};

mod boundary;
mod columns;
mod expander;
mod memory;
#[cfg(any(test, feature = "test-utils"))]
use super::ram_version::VersionCounts;
use super::TerminalEffect;
pub use boundary::{BoundaryReplay, BoundaryVersions, CutState, ReplayContext, ReplayCursor};
pub use columns::{copy_zeroed_bits, ColumnBuffers, ColumnRows, StreamingColumns};
pub use expander::{ExpanderIdentity, FragmentExpander};
use memory::ScoutMemory;

/// The complete effect of the current source row, including every port and crossing lane.
/// Row is the absolute exclusive end. All other tallies start at the segment entry.
#[derive(Clone, Copy)]
pub struct StepPrefix<'a> {
    pub row: u64,
    pub domain: Option<u8>,
    pub census: &'a Census,
    pub counts: &'a [u64],
    pub next_pc: u64,
    pub call: Option<PortCall>,
    pub port_extent: u64,
}

/// RAM publication state shared by both segment producers. Only writes since
/// the last segment entry need undo records. Dirty marks span unpublished segments.
pub struct ScoutState {
    port_origin: u64,
    post_origin: u64,
    terminal: Option<(TerminalEffect, bool)>,
    dirty: DirtyPages,
    undo: Vec<SegmentUndo>,
    retain_undo: bool,
    start: Option<SegmentStart>,
    ram_version: Option<(u64, RamVersion)>,
    footprint: Weak<Mutex<Footprint>>,
}

#[derive(Clone, Copy, Default)]
struct SlabEnd {
    row: u64,
    tape: u64,
    ports: u64,
    post: u64,
}

impl From<ReplayCursor> for SlabEnd {
    fn from(cursor: ReplayCursor) -> Self {
        Self {
            row: cursor.checkpoint.row,
            tape: cursor.checkpoint.tape_cursor,
            ports: cursor.port_cursor,
            post: cursor.post_cursor,
        }
    }
}

struct Reservation {
    remaining: usize,
    tape: usize,
    ports: usize,
    post: usize,
}

pub struct CheckpointOnly {
    frozen: Arc<Vec<SlabEnd>>,
    terminal: Option<(TerminalEffect, bool)>,
    reservation: Option<Reservation>,
    exhausted: bool,
    minimum: [i64; 65],
    touched: u128,
    single_words: u64,
    record_total: u64,
}

impl Default for CheckpointOnly {
    fn default() -> Self {
        Self {
            frozen: Arc::default(),
            terminal: None,
            reservation: None,
            exhausted: false,
            minimum: [0; 65],
            touched: 0,
            single_words: 0,
            record_total: 0,
        }
    }
}

pub type CheckpointScout = Scout<CheckpointOnly>;

trait Capture {
    fn record(&mut self) {}
    fn exhausted(&self) -> bool {
        false
    }
    fn tape_full(&mut self, _len: usize) -> bool {
        false
    }
    fn ports_full(&mut self, _ports: usize, _post: usize) -> bool {
        false
    }
    fn change(&mut self, _bucket: usize, _net: i64) {}
    fn single(&mut self) {}
    fn start(&mut self, entry: u64, device: &JoltDevice);
    fn store(&mut self, word: u64, tape_index: usize);
    fn terminal(&mut self, _effect: TerminalEffect, _panicked: bool) {}
}

impl Capture for ScoutState {
    fn terminal(&mut self, effect: TerminalEffect, before: bool) {
        self.terminal = Some((effect, before));
    }

    fn start(&mut self, entry: u64, device: &JoltDevice) {
        self.start = Some(SegmentStart {
            entry,
            output_len: device.outputs.len(),
            panicked: device.panic,
        });
        if !self.retain_undo {
            self.undo.clear();
        }
    }

    #[inline]
    fn store(&mut self, word: u64, tape_index: usize) {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.undo += 1);
        self.undo.push(SegmentUndo { word, tape_index });
        self.dirty.mark(word);
    }
}

impl Capture for CheckpointOnly {
    #[inline]
    fn record(&mut self) {
        self.record_total += 1;
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.exhausted
    }

    #[inline]
    fn tape_full(&mut self, len: usize) -> bool {
        if self.reservation.as_ref().is_some_and(|r| len >= r.tape) {
            self.exhausted = true;
        }
        self.exhausted
    }

    #[inline]
    fn ports_full(&mut self, ports: usize, post: usize) -> bool {
        self.exhausted |= self
            .reservation
            .as_ref()
            .is_some_and(|r| ports >= r.ports || post > r.post);
        self.exhausted
    }

    #[inline]
    fn change(&mut self, bucket: usize, net: i64) {
        self.touched |= 1_u128 << bucket;
        self.minimum[bucket] = self.minimum[bucket].min(net);
    }

    #[inline]
    fn single(&mut self) {
        self.single_words += 1;
    }

    fn start(&mut self, _: u64, _: &JoltDevice) {}
    fn store(&mut self, _: u64, _: usize) {}

    fn terminal(&mut self, effect: TerminalEffect, panicked: bool) {
        self.terminal = Some((effect, panicked));
    }
}

enum Engine {
    Interpreter {
        starts: Vec<Option<u8>>,
        straddles: [u8; RecordType::STRADDLE_CLASSES],
    },
    #[cfg(feature = "transpile-experimental")]
    Native(Box<NativeSegmentProgram>),
}

/// Serial execution state and the flat arrays produced since the last handoff.
pub struct Scout<C = ScoutState> {
    execution: SourceExecution,
    data: SegmentData,
    engine: Engine,
    domain_count: usize,
    capture: C,
    lowest_address: u64,
    longest_unaligned_run: usize,
    halted: bool,
    refusal: Option<SourceTraceError>,
    call_counts: CallCounts,
    scratch: [PortWords; 3],
}

/// One write, indexed from the beginning of the current tape slab.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SegmentUndo {
    pub word: u64,
    pub tape_index: usize,
}

/// Index of the entry checkpoint and device state before the first row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentStart {
    pub entry: u64,
    pub output_len: usize,
    pub panicked: bool,
}

/// Engine bound to a scout for its entire execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoutProducer {
    Interpreter,
    Native,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct CallCounts {
    keccak: [u64; 4],
    bigint: u64,
}

impl SourceTracerBackend {
    pub fn start_scout(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        domains: RecordDomains,
    ) -> Result<Scout, SegmentError> {
        self.start_scout_with_ram(program, inputs, domains, None)
    }

    /// Starts from the admitted witness image when supplied. The device supplies I/O.
    pub fn start_scout_with_ram(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        domains: RecordDomains,
        image: Option<&[(u64, u64)]>,
    ) -> Result<Scout, SegmentError> {
        self.scout_with(program, inputs, domains, image, None, ScoutState::new)
    }

    /// Always interprets the program, reusing its decode and admitted RAM when available.
    pub fn start_interpreter_scout(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        domains: RecordDomains,
        image: Option<&[(u64, u64)]>,
    ) -> Result<Scout, SegmentError> {
        let cached = program
            .cached_instructions(self.decode_mode)
            .filter(|_| self.profile == Some(program.profile()));
        self.scout_with(program, inputs, domains, image, cached, ScoutState::new)
    }

    pub fn start_checkpoint_scout(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        domains: RecordDomains,
        image: Option<&[(u64, u64)]>,
    ) -> Result<CheckpointScout, SegmentError> {
        self.scout_with(program, inputs, domains, image, None, |_| {
            Ok(CheckpointOnly::default())
        })
    }

    fn scout_with<C>(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        domains: RecordDomains,
        image: Option<&[(u64, u64)]>,
        cached: Option<(&[SourceInstruction], u64, u64)>,
        capture: impl FnOnce(u64) -> Result<C, SegmentError>,
    ) -> Result<Scout<C>, SegmentError> {
        // Validate layout and I/O before the existing source loader constructs its device.
        if self
            .profile
            .is_some_and(|profile| profile.supports_compressed())
        {
            return Err(SegmentError::Compressed);
        }
        if !program.elf_bytes().starts_with(b"\x7fELF\x02\x01") {
            return Err(SegmentError::ElfEncoding);
        }
        let device = JoltDevice::try_with_io(
            &inputs.memory_config,
            &inputs.inputs,
            &inputs.trusted_advice,
            &inputs.untrusted_advice,
        )?;
        let layout = &device.memory_layout;
        if layout.ram_size()? > isize::MAX as u64 || layout.max_output_size > isize::MAX as u64 {
            return Err(SegmentError::Geometry);
        }
        let execution = self.start_execution_mode(
            program,
            inputs,
            None,
            Some(ScoutInput {
                device,
                image,
                cached,
            }),
        )?;
        let mut starts = vec![None; execution.program.instructions.len()];
        for (pc, domain) in domains.starts {
            if let Some(index) = execution.program.table.lookup(pc) {
                starts[index as usize] = domain;
            }
        }
        let engine = Engine::Interpreter {
            starts,
            straddles: domains.straddles,
        };
        Scout::from_execution(execution, engine, domains.count, capture)
    }
}

impl<C> Scout<C> {
    fn from_execution(
        execution: SourceExecution,
        engine: Engine,
        domain_count: usize,
        capture: impl FnOnce(u64) -> Result<C, SegmentError>,
    ) -> Result<Self, SegmentError> {
        let layout = &execution.cpu.ram.jolt_device.memory_layout;
        let lowest_address = layout.get_lowest_address();
        let layout_bytes = layout
            .heap_end
            .checked_sub(lowest_address)
            .ok_or(SegmentError::Geometry)?;
        Ok(Scout {
            execution,
            data: SegmentData::default(),
            engine,
            domain_count,
            capture: capture(layout_bytes)?,
            lowest_address,
            longest_unaligned_run: 0,
            halted: false,
            refusal: None,
            call_counts: CallCounts::default(),
            scratch: port_scratch(0),
        })
    }
}

/// Request-local accounting for detached replay slabs and published RAM.
#[derive(Clone, Default)]
pub struct ScoutFootprint(Arc<Mutex<Footprint>>);

#[derive(Default)]
struct Footprint {
    bytes: usize,
    cuts: usize,
    pages: HashSet<usize>,
    failed: bool,
}

impl Footprint {
    fn publish(&mut self, version: Option<&RamVersion>, bytes: usize) {
        if self.failed {
            return;
        }
        let ram = match version {
            Some(ram) => ram.retained_bytes(&mut self.pages),
            None => Some(0),
        };
        match ram.and_then(|ram| self.bytes.checked_add(ram)?.checked_add(bytes)) {
            Some(total) => {
                self.bytes = total;
                self.cuts += 1;
            }
            None => self.failed = true,
        }
    }
}

impl ScoutFootprint {
    /// Returns no count on incomplete publication or accounting failure.
    pub fn bytes(&self, cuts: usize) -> Option<usize> {
        let state = self.0.lock().ok()?;
        (!state.failed && state.cuts == cuts).then_some(state.bytes)
    }
}

impl ScoutState {
    fn new(bytes: u64) -> Result<Self, SegmentError> {
        let bitmap_len = usize::try_from(bytes.div_ceil(8 * PAGE_WORDS * u64::BITS as u64))
            .map_err(|_| SegmentError::Geometry)?;
        Ok(ScoutState {
            port_origin: 0,
            post_origin: 0,
            terminal: None,
            dirty: DirtyPages::new(bitmap_len),
            undo: Vec::new(),
            retain_undo: false,
            start: None,
            ram_version: None,
            footprint: Weak::new(),
        })
    }
}

impl Scout {
    /// Starts from the admitted image. A cold or in-progress translation
    /// uses the portable engine without invoking or waiting for a compiler.
    pub fn for_program(
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        mode: DecodeMode,
        protected: Option<ProtectedWords>,
        inputs: TraceInputs,
        domains: RecordDomains,
        image: &[(u64, u64)],
    ) -> Result<Self, SegmentError> {
        #[cfg(feature = "transpile-experimental")]
        if let Some(native) =
            NativeSegmentProgram::cached(program, mode, bytecode, protected.as_ref(), &domains)
        {
            return Ok(native.start_with_ram(inputs, Some(image))?);
        }
        let mut backend = SourceTracerBackend::for_bytecode(bytecode, mode);
        if let Some(words) = protected {
            backend = backend.with_protected_words(words);
        }
        backend.start_interpreter_scout(program, inputs, domains, Some(image))
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn native(
        execution: SourceExecution,
        kernel: NativeSegmentProgram,
        domains: usize,
    ) -> Result<Self, SegmentError> {
        let mut scout = Self::from_execution(
            execution,
            Engine::Native(Box::new(kernel)),
            domains,
            ScoutState::new,
        )?;
        scout.scratch = port_scratch(25);
        Ok(scout)
    }

    /// A weak observer lets the caller stop accounting as soon as it discards its cuts.
    pub fn track_retention(&mut self, footprint: &ScoutFootprint) {
        let program = &self.execution.program;
        if let Ok(mut state) = footprint.0.lock() {
            let instructions = program
                .instructions
                .capacity()
                .saturating_mul(size_of::<DecodedInstruction>());
            let table = &program.table;
            let slots = table.slots.capacity().saturating_mul(size_of::<u32>());
            let calls = table.port_calls.len().saturating_mul(size_of::<u64>());
            state.bytes = size_of::<SourceProgram>()
                .saturating_add(instructions)
                .saturating_add(size_of_val(program.compiled.as_ref()))
                .saturating_add(slots)
                .saturating_add(calls);
        }
        self.capture.footprint = Arc::downgrade(&footprint.0);
    }

    fn terminal_bytes(&self) -> usize {
        let engine = match &self.engine {
            Engine::Interpreter { starts, .. } => {
                starts.capacity().saturating_mul(size_of::<Option<u8>>())
            }
            #[cfg(feature = "transpile-experimental")]
            Engine::Native(native) => size_of_val(native.as_ref()) + size_of::<TranspiledProgram>(),
        };
        let dirty = &self.capture.dirty;
        let undo = self
            .capture
            .undo
            .capacity()
            .saturating_mul(size_of::<SegmentUndo>());
        let scratch = self.scratch.iter().fold(0_usize, |sum, port| {
            let deltas = port.xor_deltas.as_ref().map_or(0, Vec::capacity);
            sum.saturating_add(port.pre_words.capacity())
                .saturating_add(deltas)
        });
        let words = dirty
            .bits
            .capacity()
            .saturating_add(dirty.pages.capacity())
            .saturating_add(scratch);
        size_of::<Scout>()
            .saturating_add(self.execution.cpu.ram.heap_bytes())
            .saturating_add(self.data.heap_bytes())
            .saturating_add(engine)
            .saturating_add(undo)
            .saturating_add(words.saturating_mul(size_of::<u64>()))
    }

    pub fn producer(&self) -> ScoutProducer {
        match self.engine {
            Engine::Interpreter { .. } => ScoutProducer::Interpreter,
            #[cfg(feature = "transpile-experimental")]
            Engine::Native(_) => ScoutProducer::Native,
        }
    }

    pub fn undo(&self) -> &[SegmentUndo] {
        &self.capture.undo
    }

    /// Retains undo records across multiple segments when `retain` is true so
    /// a deferred cut check can rewind live RAM to an earlier segment in the slab.
    pub const fn set_retain_undo(&mut self, retain: bool) {
        self.capture.retain_undo = retain;
    }

    /// Clears retained undo records after all pending segments have been verified.
    pub fn clear_undo(&mut self) {
        self.capture.undo.clear();
    }

    pub const fn port_origin(&self) -> u64 {
        self.capture.port_origin
    }

    pub const fn post_origin(&self) -> u64 {
        self.capture.post_origin
    }

    pub fn dirty_pages(&self) -> &[u64] {
        &self.capture.dirty.pages
    }

    pub const fn segment_start(&self) -> Option<SegmentStart> {
        self.capture.start
    }

    /// Copies live memory into a freshly zeroed witness RAM buffer, leaving
    /// untouched zero pages unfaulted.
    pub fn copy_final_ram_into_zeroed(&self, target: &mut [u64]) {
        const CHUNK: usize = 4096;
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.final_scans += 1);
        let memory = &self.execution.cpu.ram;
        let (backing, touched) = memory.data.flat_parts();
        let ram = &backing[..touched];
        let lowest = self.lowest_address;
        let first = ((RAM_START_ADDRESS - lowest) / 8) as usize;
        let io_end = first.min(target.len());
        if io_end != 0 {
            target[..io_end]
                .par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, dst)| {
                    let base = chunk_idx * CHUNK;
                    for (offset, slot) in dst.iter_mut().enumerate() {
                        let address = lowest + 8 * (base + offset) as u64;
                        if memory.is_observable(address, false) {
                            let value = memory.peek_doubleword_raw(address);
                            if value != 0 {
                                *slot = value;
                            }
                        }
                    }
                });
        }
        let copy_len = ram.len().min(target.len().saturating_sub(first));
        if copy_len != 0 {
            target[first..first + copy_len]
                .par_chunks_mut(CHUNK)
                .zip(ram[..copy_len].par_chunks(CHUNK))
                .for_each(|(dst, src)| {
                    if src.iter().any(|&word| word != 0) {
                        dst.copy_from_slice(src);
                    }
                });
        }
    }

    /// Reads the live memory in witness word order, including domain padding.
    pub fn final_ram(&self, words: usize) -> impl IndexedParallelIterator<Item = u64> + '_ {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.final_scans += 1);
        let memory = &self.execution.cpu.ram;
        let (backing, touched) = memory.data.flat_parts();
        let ram = &backing[..touched];
        let lowest = self.lowest_address;
        let first = ((RAM_START_ADDRESS - lowest) / 8) as usize;
        (0..words).into_par_iter().map(move |word| {
            if let Some(index) = word.checked_sub(first) {
                return ram.get(index).copied().unwrap_or(0);
            }
            let address = lowest + 8 * word as u64;
            if memory.is_observable(address, false) {
                memory.peek_doubleword_raw(address)
            } else {
                0
            }
        })
    }

    /// Access word indices are relative to the layout's lowest address.
    /// Page indices group 4096 consecutive words in the same address space.
    pub fn take_dirty_pages(&mut self) -> Vec<u64> {
        self.capture.dirty.take()
    }

    fn advance_origins(&mut self) {
        self.capture.port_origin += self.data.ports.len() as u64;
        self.capture.post_origin += self.data.post_words.len() as u64;
    }

    /// Moves the current slab to the expansion workers and starts a new one.
    pub fn take_data(&mut self) -> SegmentData {
        if let Some(observer) = self.capture.footprint.upgrade() {
            if let Ok(mut state) = observer.lock() {
                let ram = self.capture.ram_version.as_ref().map(|(_, ram)| ram);
                state.publish(ram, self.terminal_bytes());
            }
        }
        self.take_segment_slab()
    }

    /// Detaches the accumulated segments without mutating dirty pages, RAM
    /// versions, or cut footprint accounting.
    pub fn take_segment_slab(&mut self) -> SegmentData {
        self.take_segment_slab_reusing(None)
    }

    /// Like [`Self::take_segment_slab`], installing a cleared recycled slab as
    /// the next accumulation buffer when supplied.
    pub fn take_segment_slab_reusing(&mut self, spare: Option<SegmentData>) -> SegmentData {
        self.advance_origins();
        self.capture.undo.clear();
        self.capture.start = None;
        self.replace_slab_with(spare)
    }

    /// Clears the current slab and reuses its storage.
    pub fn clear_data(&mut self) {
        self.advance_origins();
        self.capture.undo.clear();
        self.capture.start = None;
        self.data.tape_origin += self.data.tape.len() as u64;
        self.data.tape.clear();
        self.data.checkpoints.clear();
        self.data.ports.clear();
        self.data.post_words.clear();
        self.data.record_counts.clear();
    }

    /// Runs to the next aligned segment boundary or halt. If execution refuses
    /// a row after completing a prefix, the next call returns the refusal.
    pub fn next_segment(&mut self) -> Result<Option<Segment>, SegmentError> {
        let _ = self
            .capture
            .post_origin
            .checked_add(self.data.post_words.len() as u64)
            .and_then(|n| n.checked_add((SEGMENT_ROWS as u64 + 1) * 25))
            .ok_or(SegmentError::Geometry)?;
        #[cfg(feature = "transpile-experimental")]
        if matches!(self.engine, Engine::Native(_)) {
            return self.advance_with(|scout, segment, _| {
                let state = &mut scout.capture;
                let Engine::Native(kernel) = &scout.engine else {
                    return Err(SegmentError::Geometry);
                };
                kernel.run(
                    &mut scout.execution,
                    &mut scout.data,
                    &mut state.undo,
                    &mut state.dirty,
                    &mut segment.census,
                    &mut scout.scratch,
                    &mut scout.call_counts,
                    &mut state.terminal,
                )
            });
        }
        self.advance::<false, _, _>(|_, _| false, |_| {})
    }
}

impl CheckpointScout {
    /// Set hard limits for one slab and one pair of checkpoints. After indexing
    /// each pair, the caller releases it before executing the next segment.
    pub fn reserve(
        &mut self,
        segments: usize,
        tape_words: usize,
        ports: usize,
        post_words: usize,
    ) -> Result<(), SegmentError> {
        let counts = self
            .domain_count
            .checked_mul(segments)
            .ok_or(SegmentError::Geometry)?;
        let data = &mut self.data;
        if self.capture.reservation.is_some()
            || self.capture.exhausted
            || !data.checkpoints.is_empty()
            || !data.tape.is_empty()
            || !data.record_counts.is_empty()
        {
            return Err(SegmentError::Geometry);
        }
        data.tape
            .try_reserve_exact(tape_words)
            .map_err(|_| SegmentError::Geometry)?;
        data.ports
            .try_reserve_exact(ports)
            .map_err(|_| SegmentError::Geometry)?;
        data.post_words
            .try_reserve_exact(post_words)
            .map_err(|_| SegmentError::Geometry)?;
        data.checkpoints
            .try_reserve_exact(2)
            .map_err(|_| SegmentError::Geometry)?;
        data.record_counts
            .try_reserve_exact(counts)
            .map_err(|_| SegmentError::Geometry)?;
        self.capture.reservation = Some(Reservation {
            remaining: segments,
            tape: tape_words,
            ports,
            post: post_words,
        });
        Ok(())
    }

    #[inline]
    pub fn release_checkpoints(&mut self) {
        let checkpoints = &mut self.data.checkpoints;
        if let Some(exit) = checkpoints.pop() {
            checkpoints.clear();
            checkpoints.push(exit);
        }
    }

    pub fn take_data(&mut self) -> SegmentData {
        let end = SlabEnd::from(self.cursor());
        if end.row != self.origin().row {
            Arc::make_mut(&mut self.capture.frozen).push(end);
        }
        self.capture.reservation = None;
        let mut slab = self.replace_slab();
        if slab.checkpoints.len() == 1 {
            slab.checkpoints.clear();
        }
        if slab.checkpoints.is_empty() {
            self.data.checkpoints = mem::take(&mut slab.checkpoints);
        }
        slab
    }

    fn origin(&self) -> SlabEnd {
        self.capture.frozen.last().copied().unwrap_or_default()
    }

    #[inline]
    pub fn cursor(&self) -> ReplayCursor {
        let origin = self.origin();
        ReplayCursor {
            checkpoint: self
                .data
                .checkpoints
                .last()
                .copied()
                .unwrap_or_else(|| self.checkpoint()),
            output_len: self.device().outputs.len(),
            panicked: self
                .capture
                .terminal
                .map_or_else(|| self.panicked(), |(_, before)| before),
            port_cursor: origin.ports + self.data.ports.len() as u64,
            post_cursor: origin.post + self.data.post_words.len() as u64,
        }
    }

    pub fn terminal(&self) -> Option<TerminalEffect> {
        self.capture.terminal.map(|(effect, _)| effect)
    }

    pub const fn minimum(&self) -> &[i64; 65] {
        &self.capture.minimum
    }

    pub const fn touched(&self) -> u128 {
        self.capture.touched
    }

    pub const fn record_total(&self) -> u64 {
        self.capture.record_total
    }

    pub const fn single_words(&self) -> u64 {
        self.capture.single_words
    }

    /// Same guest and tape as the observed run, without incremental prefix work.
    pub fn next_guest(&mut self) -> Result<Option<Segment>, SegmentError> {
        self.next_checked::<false>(|_, _| false, |_| {})
    }

    pub fn next_observed(
        &mut self,
        observe: impl FnMut(StepPrefix<'_>),
    ) -> Result<Option<Segment>, SegmentError> {
        self.next_checked::<true>(|_, _| true, observe)
    }

    /// Report the requested first prefix, records and increases of the access extent.
    pub fn next_transitions(
        &mut self,
        mut first: bool,
        mut access: u64,
        observe: impl FnMut(StepPrefix<'_>),
    ) -> Result<Option<Segment>, SegmentError> {
        self.next_checked::<true>(
            |domain, highest| {
                if !first && domain.is_none() && highest < access {
                    return false;
                }
                first = false;
                access = access.max(highest + 1);
                true
            },
            observe,
        )
    }

    fn next_checked<const TRACK: bool>(
        &mut self,
        trigger: impl FnMut(Option<u8>, u64) -> bool,
        observe: impl FnMut(StepPrefix<'_>),
    ) -> Result<Option<Segment>, SegmentError> {
        if self.capture.exhausted {
            return Err(SegmentError::Capacity);
        }
        if let Some(limit) = &self.capture.reservation {
            if !self.halted
                && self.refusal.is_none()
                && (limit.remaining == 0 || self.data.checkpoints.len() >= 2)
            {
                self.halted =
                    self.execution
                        .program
                        .halt_at_pc(&mut self.execution.cpu, |effect, before| {
                            self.capture.terminal(effect, before);
                        });
                if !self.halted {
                    return Err(SegmentError::Capacity);
                }
                return Ok(None);
            }
        }
        let origin = self.origin();
        let _ = origin
            .ports
            .checked_add(self.data.ports.len() as u64)
            .and_then(|end| end.checked_add(SEGMENT_ROWS as u64))
            .ok_or(SegmentError::Geometry)?;
        let _ = origin
            .post
            .checked_add(self.data.post_words.len() as u64)
            .and_then(|end| end.checked_add(SEGMENT_ROWS as u64 * 25))
            .ok_or(SegmentError::Geometry)?;
        let mut touched = self.capture.touched;
        while touched != 0 {
            self.capture.minimum[touched.trailing_zeros() as usize] = 0;
            touched &= touched - 1;
        }
        self.capture.touched = 0;
        self.capture.single_words = 0;
        self.capture.record_total = 0;
        let next = self.advance::<TRACK, _, _>(trigger, observe)?;
        if self.capture.exhausted {
            return Err(SegmentError::Capacity);
        }
        if next.is_some() {
            if let Some(limit) = &mut self.capture.reservation {
                limit.remaining -= 1;
            }
        }
        Ok(next)
    }
}

impl<C> Scout<C> {
    pub const fn longest_unaligned_run(&self) -> usize {
        self.longest_unaligned_run
    }

    pub const fn data(&self) -> &SegmentData {
        &self.data
    }

    pub fn panicked(&self) -> bool {
        self.device().panic
    }

    pub fn device(&self) -> &JoltDevice {
        &self.execution.cpu.ram.jolt_device
    }

    pub fn dimensions(&self) -> ExecutionDimensions {
        ExecutionDimensions {
            ends_in_halt: self.halted,
            ..self.execution.dimensions
        }
    }

    pub const fn pending_refusal(&self) -> Option<SourceTraceError> {
        self.refusal
    }

    pub const fn keccak_counts(&self) -> [u64; 4] {
        self.call_counts.keccak
    }

    pub const fn bigint_calls(&self) -> u64 {
        self.call_counts.bigint
    }

    pub fn expander(&self) -> FragmentExpander {
        FragmentExpander {
            program: Arc::clone(&self.execution.program),
            replay: Arc::clone(&self.execution.program.compiled),
            word_zero_address: self.lowest_address,
            longest_unaligned_run: self.longest_unaligned_run,
        }
    }

    /// Pre-sizes the current empty slab to avoid repeated growth reallocations
    /// and page-table shootdowns during long streaming chunks.
    pub fn reserve_slab(
        &mut self,
        tape: usize,
        checkpoints: usize,
        ports: usize,
        post_words: usize,
        record_counts: usize,
    ) {
        let data = &mut self.data;
        let _ = data.tape.try_reserve(tape.saturating_sub(data.tape.len()));
        let _ = data
            .checkpoints
            .try_reserve(checkpoints.saturating_sub(data.checkpoints.len()));
        let _ = data
            .ports
            .try_reserve(ports.saturating_sub(data.ports.len()));
        let _ = data
            .post_words
            .try_reserve(post_words.saturating_sub(data.post_words.len()));
        let _ = data
            .record_counts
            .try_reserve(record_counts.saturating_sub(data.record_counts.len()));
    }

    fn replace_slab(&mut self) -> SegmentData {
        self.replace_slab_with(None)
    }

    fn replace_slab_with(&mut self, spare: Option<SegmentData>) -> SegmentData {
        let tape_origin = self.data.tape_origin + self.data.tape.len() as u64;
        let mut next = spare.unwrap_or_default();
        next.clear_retaining_capacity();
        next.tape_origin = tape_origin;
        mem::replace(&mut self.data, next)
    }

    pub fn checkpoint(&self) -> Checkpoint {
        self.checkpoint_at(self.data.tape_origin + self.data.tape.len() as u64)
    }

    fn checkpoint_at(&self, tape_cursor: u64) -> Checkpoint {
        let cpu = &self.execution.cpu;
        let word_zero = if cpu.ram.is_observable(self.lowest_address, false) {
            cpu.ram.peek_doubleword_raw(self.lowest_address)
        } else {
            0
        };
        Checkpoint::capture(cpu, tape_cursor, word_zero)
    }

    fn advance<const TRACK: bool, P: FnMut(Option<u8>, u64) -> bool, F: FnMut(StepPrefix<'_>)>(
        &mut self,
        trigger: P,
        observe: F,
    ) -> Result<Option<Segment>, SegmentError>
    where
        C: Capture,
    {
        self.advance_with(|scout, segment, checkpoint| {
            let (starts, straddles) = match &scout.engine {
                Engine::Interpreter { starts, straddles } => (starts, *straddles),
                #[cfg(feature = "transpile-experimental")]
                Engine::Native(_) => return Err(SegmentError::Geometry),
            };
            let first_count = segment.census.record_start as usize;
            let more = scout
                .execution
                .program
                .run_steps_mode::<false, ScoutMemory<'_, C, P, F, TRACK>>(
                    &mut scout.execution.cpu,
                    &mut scout.execution.dimensions,
                    |_, _| {},
                    None,
                    Some(SEGMENT_ROWS),
                    |_| {},
                    &mut ScoutMemory {
                        tape: &mut scout.data.tape,
                        ports: &mut scout.data.ports,
                        post_words: &mut scout.data.post_words,
                        census: &mut segment.census,
                        counts: &mut scout.data.record_counts[first_count..],
                        starts,
                        straddles,
                        lowest_address: scout.lowest_address,
                        capture: &mut scout.capture,
                        first_row: checkpoint.row,
                        first_word: checkpoint.tape_cursor - scout.data.tape_origin,
                        domain: None,
                        call: None,
                        port_extent: 0,
                        trigger,
                        observe,
                        call_counts: &mut scout.call_counts,
                    },
                    &mut scout.scratch,
                );
            Ok(more)
        })
    }

    fn advance_with(
        &mut self,
        produce: impl FnOnce(
            &mut Self,
            &mut Segment,
            Checkpoint,
        ) -> Result<Result<bool, SourceTraceError>, SegmentError>,
    ) -> Result<Option<Segment>, SegmentError>
    where
        C: Capture,
    {
        if let Some(error) = self.refusal {
            return Err(error.into());
        }
        if self.halted {
            return Ok(None);
        }
        let _span = trace_span!("trace.scout").entered();
        let checkpoint = self
            .data
            .checkpoints
            .last()
            .copied()
            .unwrap_or_else(|| self.checkpoint());
        let max_rows = SEGMENT_ROWS + self.longest_unaligned_run.max(1);
        let _ = self
            .execution
            .dimensions
            .trace_length
            .checked_add(max_rows)
            .ok_or(SegmentError::Geometry)?;
        let _ = checkpoint
            .tape_cursor
            .checked_add((max_rows * 42) as u64)
            .ok_or(SegmentError::Geometry)?;
        if self.data.checkpoints.is_empty() {
            self.data.checkpoints.push(checkpoint);
        }
        if self
            .execution
            .program
            .halt_at_pc(&mut self.execution.cpu, |effect, before| {
                self.capture.terminal(effect, before);
            })
        {
            self.halted = true;
            return Ok(None);
        }
        let entry = (self.data.checkpoints.len() - 1) as u64;
        let mut segment = Segment {
            entry,
            exit: entry + 1,
            port_start: self.data.ports.len() as u64,
            port_end: self.data.ports.len() as u64,
            census: Census {
                record_start: self.data.record_counts.len() as u64,
                ..Census::default()
            },
        };
        let cpu = &self.execution.cpu;
        self.capture.start(entry, &cpu.ram.jolt_device);
        let first_count = self.data.record_counts.len();
        self.data
            .record_counts
            .resize(first_count + self.domain_count, 0);
        let more = produce(self, &mut segment, checkpoint)?;
        match more {
            Ok(more) => self.halted = !more,
            Err(error) => self.refusal = Some(error),
        }
        let exit = self.checkpoint();
        segment.port_end = self.data.ports.len() as u64;
        segment.census.tape_words = exit.tape_cursor - checkpoint.tape_cursor;
        if segment.census.rows == 0 {
            self.data.record_counts.truncate(first_count);
            return more.map(|_| None).map_err(SegmentError::from);
        }
        self.data.checkpoints.push(exit);
        Ok(Some(segment))
    }
}

#[cfg(test)]
mod tests;
