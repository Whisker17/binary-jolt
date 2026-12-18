#[cfg(any(test, feature = "test-utils"))]
use super::VersionCounts;
use super::{Footprint, SlabEnd};
use binary_jolt_isa::Stride;
use common::{
    jolt_device::{JoltDevice, MemoryLayout},
    protected_words::ProtectedWords,
};
use std::sync::{Arc, Mutex, Weak};
use tracing::info_span;

use super::super::super::ram::SourceMemory;
use super::super::replay::{BoundaryRow, OutputReplay, ReplayState};
use super::super::PortRecord;
use super::{
    Checkpoint, CheckpointScout, DirtyPages, Fragment, FragmentExpander, RamVersion, Scout,
    Segment, SegmentData, SegmentError, SegmentStart, SegmentUndo, TerminalEffect,
};

/// Architectural and device state after an accepted row, with immutable RAM.
pub struct CutState {
    pub port_cursor: u64,
    pub post_cursor: u64,
    pub checkpoint: Checkpoint,
    pub output_len: usize,
    pub panicked: bool,
    pub ram: RamVersion,
}

#[derive(Clone, Copy)]
struct CutMeta {
    pc: u64,
    row: u64,
    tape_cursor: u64,
    word_zero: u64,
    output_len: usize,
    panicked: bool,
    port_cursor: u64,
    post_cursor: u64,
}

impl CutMeta {
    fn from_cursor(cursor: &ReplayCursor) -> Self {
        Self {
            pc: cursor.checkpoint.pc,
            row: cursor.checkpoint.row,
            tape_cursor: cursor.checkpoint.tape_cursor,
            word_zero: cursor.checkpoint.word_zero,
            output_len: cursor.output_len,
            panicked: cursor.panicked,
            port_cursor: cursor.port_cursor,
            post_cursor: cursor.post_cursor,
        }
    }

    fn into_point(self, registers: [u64; 32], port_origin: u64) -> CutPoint {
        CutPoint {
            cursor: ReplayCursor {
                checkpoint: Checkpoint {
                    registers,
                    pc: self.pc,
                    row: self.row,
                    tape_cursor: self.tape_cursor,
                    word_zero: self.word_zero,
                },
                output_len: self.output_len,
                panicked: self.panicked,
                port_cursor: self.port_cursor,
                post_cursor: self.post_cursor,
            },
            port_origin,
        }
    }
}

/// Aligned replay positions available to the cutter at the current row.
pub struct BoundaryReplay {
    regs: *const [u64; 33],
    port_origin: u64,
    aligned_meta: CutMeta,
    aligned_snapshot: Option<CutPoint>,
    undo_reg1: (u8, u64),
    undo_reg2: (u8, u64),
    current: Option<CutMeta>,
}

/// Publishes ordered cuts from the detached slab while borrowing live memory.
pub struct BoundaryVersions<'a> {
    memory: &'a SourceMemory,
    dirty: &'a mut DirtyPages,
    version: &'a mut Option<(u64, RamVersion)>,
    lowest_address: u64,
    undo: &'a [SegmentUndo],
    tape_origin: u64,
    tape_words: usize,
    footprint: &'a Weak<Mutex<Footprint>>,
    slab_bytes: Option<usize>,
}

/// A replay position at an aligned instruction boundary, before RAM publication.
#[derive(Clone, Copy)]
pub struct CutPoint {
    cursor: ReplayCursor,
    port_origin: u64,
}

impl CutPoint {
    pub const fn checkpoint(&self) -> &Checkpoint {
        &self.cursor.checkpoint
    }

    /// Exclusive slab-local port index for splitting this segment.
    pub const fn port_cursor(&self) -> u64 {
        self.cursor.port_cursor - self.port_origin
    }

    /// Absolute replay position, including the post-word stream.
    pub const fn cursor(&self) -> ReplayCursor {
        self.cursor
    }

    fn with_ram(&self, ram: RamVersion) -> CutState {
        CutState {
            port_cursor: self.cursor.port_cursor,
            post_cursor: self.cursor.post_cursor,
            checkpoint: self.cursor.checkpoint,
            output_len: self.cursor.output_len,
            panicked: self.cursor.panicked,
            ram,
        }
    }
}

impl Scout {
    /// Absolute live position. A terminal effect is separate from the last row.
    pub fn cursor(&self) -> ReplayCursor {
        ReplayCursor {
            checkpoint: self.checkpoint(),
            output_len: self.device().outputs.len(),
            panicked: self
                .capture
                .terminal
                .map_or_else(|| self.panicked(), |(_, before)| before),
            port_cursor: self.capture.port_origin + self.data.ports.len() as u64,
            post_cursor: self.capture.post_origin + self.data.post_words.len() as u64,
        }
    }

    pub fn terminal(&self) -> Option<TerminalEffect> {
        self.capture.terminal.map(|(effect, _)| effect)
    }

    /// Publishes RAM at the live boundary and clears its dirty marks.
    pub fn cut_state(&mut self) -> CutState {
        let point = CutPoint {
            cursor: ReplayCursor {
                panicked: self.panicked(),
                ..self.cursor()
            },
            port_origin: self.capture.port_origin,
        };
        let memory = &self.execution.cpu.ram;
        let pages = &self.capture.dirty.pages;
        let ram = match &self.capture.ram_version {
            Some((_, previous)) => info_span!("trace.cut_wait", dirty_pages = pages.len())
                .in_scope(|| previous.refresh(memory, self.lowest_address, pages)),
            None => info_span!("trace.initial_ram")
                .in_scope(|| RamVersion::from_memory(memory, self.lowest_address, pages)),
        };
        self.capture.dirty.clear();
        self.capture.ram_version = Some((point.checkpoint().row, ram.clone()));
        point.with_ram(ram)
    }

    /// Detaches the slab while retaining the live RAM and its segment undo log.
    pub fn take_boundary_data(&mut self) -> (SegmentData, BoundaryVersions<'_>) {
        self.take_boundary_data_reusing(None)
    }

    /// Like [`Self::take_boundary_data`], installing a cleared recycled slab for
    /// subsequent segments when supplied.
    pub fn take_boundary_data_reusing(
        &mut self,
        spare: Option<SegmentData>,
    ) -> (SegmentData, BoundaryVersions<'_>) {
        self.capture.start = None;
        self.advance_origins();
        let data = self.replace_slab_with(spare);
        let versions = BoundaryVersions {
            memory: &self.execution.cpu.ram,
            dirty: &mut self.capture.dirty,
            version: &mut self.capture.ram_version,
            lowest_address: self.lowest_address,
            undo: &self.capture.undo,
            tape_origin: data.tape_origin,
            tape_words: data.tape.len(),
            footprint: &self.capture.footprint,
            slab_bytes: Some(
                data.heap_bytes()
                    .saturating_add(size_of::<SegmentData>())
                    .saturating_add(size_of::<[Checkpoint; 2]>())
                    .saturating_add(self.domain_count.saturating_mul(size_of::<u64>())),
            ),
        };
        (data, versions)
    }

    /// Replays the current segment from its tape. The scout stays at its live end.
    pub fn replay_boundary<E>(
        &mut self,
        segment: &Segment,
        on_row: impl FnMut(BoundaryRow, &BoundaryReplay) -> Result<(), E>,
    ) -> Result<Result<(), E>, SegmentError> {
        let _span = info_span!("trace.boundary").entered();
        let start = self.capture.start.take().ok_or(SegmentError::NoSegment)?;
        if segment.entry != start.entry || segment.exit != start.entry + 1 {
            return Err(SegmentError::Geometry);
        }
        let fragment = Fragment::from_segment(segment, &self.data)?;
        let port_origin = self.capture.port_origin;
        let post = fragment
            .ports
            .first()
            .map_or(self.data.post_words.len() as u64, |port| port.post_start);
        let aligned = CutPoint {
            port_origin,
            cursor: ReplayCursor {
                checkpoint: fragment.entry,
                output_len: start.output_len,
                panicked: start.panicked,
                port_cursor: port_origin + segment.port_start,
                post_cursor: self.capture.post_origin + post,
            },
        };
        let memory = &self.execution.cpu.ram;
        self.expander().replay_boundary_rows(
            fragment,
            OutputReplay {
                layout: &memory.jolt_device.memory_layout,
                protected: memory.source_protected_words.as_ref(),
                len: start.output_len,
                panicked: start.panicked,
            },
            &aligned,
            on_row,
        )
    }
}

/// All stream cursors are absolute. The terminal cursor precedes the halt effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayCursor {
    pub checkpoint: Checkpoint,
    pub output_len: usize,
    pub panicked: bool,
    pub port_cursor: u64,
    pub post_cursor: u64,
}

#[derive(Clone)]
struct ObservedHalt {
    entry: ReplayCursor,
    effect: TerminalEffect,
    outputs: Vec<u8>,
    panicked: bool,
}

#[derive(Clone)]
pub struct ReplayContext {
    expander: FragmentExpander,
    layout: MemoryLayout,
    protected: Option<ProtectedWords>,
    terminal: Option<ObservedHalt>,
    frozen: Arc<Vec<SlabEnd>>,
    limit: SlabEnd,
}

impl CheckpointScout {
    pub fn replay_context(&self) -> ReplayContext {
        let cursor = self.cursor();
        ReplayContext {
            expander: self.expander(),
            frozen: Arc::clone(&self.capture.frozen),
            limit: SlabEnd::from(cursor),
            layout: self.device().memory_layout.clone(),
            protected: self.execution.cpu.ram.source_protected_words.clone(),
            terminal: self.terminal().map(|effect| ObservedHalt {
                entry: cursor,
                effect,
                outputs: self.device().outputs.clone(),
                panicked: self.panicked(),
            }),
        }
    }
}

impl ReplayContext {
    /// Replay a retained interval without consulting the live guest or latching a halt.
    pub fn replay<E: From<SegmentError>>(
        &self,
        fragment: Fragment<'_>,
        entry: ReplayCursor,
        exit: ReplayCursor,
        on_row: impl FnMut(BoundaryRow, ReplayCursor) -> Result<(), E>,
    ) -> Result<(), E> {
        let _span = info_span!("trace.boundary").entered();
        let i = self
            .frozen
            .partition_point(|s| s.row <= entry.checkpoint.row);
        let origin = self.frozen[..i].last().copied().unwrap_or_default();
        let end = self.frozen.get(i).copied().unwrap_or(self.limit);
        if entry.checkpoint.tape_cursor < origin.tape
            || entry.port_cursor < origin.ports
            || entry.post_cursor < origin.post
            || exit.checkpoint.row > end.row
            || exit.checkpoint.tape_cursor > end.tape
            || exit.port_cursor > end.ports
            || exit.post_cursor > end.post
            || fragment.ports.first().is_some_and(|record| {
                origin.post.checked_add(record.post_start) != Some(entry.post_cursor)
            })
            || fragment.entry != entry.checkpoint
            || fragment.exit != exit.checkpoint
            || entry.port_cursor.checked_add(fragment.ports.len() as u64) != Some(exit.port_cursor)
            || entry.output_len > exit.output_len
            || exit.output_len as u64 > self.layout.max_output_size
            || entry.post_cursor > exit.post_cursor
        {
            return Err(SegmentError::Geometry.into());
        }
        self.expander.replay_io(
            fragment,
            OutputReplay {
                layout: &self.layout,
                protected: self.protected.as_ref(),
                len: entry.output_len,
                panicked: entry.panicked,
            },
            entry.port_cursor,
            entry.post_cursor,
            Some(&exit),
            on_row,
        )?
    }

    /// Apply the decoded halt to a copy of its pre-step latch and check the guest result.
    pub fn validate_terminal(
        &self,
        exit: ReplayCursor,
        effect: TerminalEffect,
        device: &JoltDevice,
    ) -> Result<(), SegmentError> {
        let observed = self.terminal.as_ref().ok_or(SegmentError::Geometry)?;
        let pc = exit.checkpoint.pc;
        let program = &self.expander.program;
        let decoded = program
            .table
            .lookup(pc)
            .and_then(|index| program.instructions.get(index as usize))
            .and_then(|instruction| TerminalEffect::decode(instruction.kind));
        if !Stride::FULL.is_text_pc(pc)
            || decoded != Some(effect)
            || effect != observed.effect
            || exit != observed.entry
            || effect.panicked(exit.panicked) != observed.panicked
            || device.panic != observed.panicked
            || device.memory_layout != self.layout
            || exit.output_len != device.outputs.len()
            || device.outputs != observed.outputs
        {
            return Err(SegmentError::ExitMismatch {
                row: exit.checkpoint.row,
            });
        }
        Ok(())
    }
}

impl FragmentExpander {
    fn replay_boundary_rows<E>(
        &self,
        fragment: Fragment<'_>,
        output: OutputReplay<'_>,
        initial_aligned: &CutPoint,
        mut on_row: impl FnMut(BoundaryRow, &BoundaryReplay) -> Result<(), E>,
    ) -> Result<Result<(), E>, SegmentError> {
        let port_origin = initial_aligned.port_origin;
        let port_start = initial_aligned.cursor.port_cursor;
        let post_start = initial_aligned.cursor.post_cursor;
        let mut state = ReplayState::new();
        let mut replay = self.begin::<true>(&mut state, fragment, Some(output))?;
        let mut aligned_meta = CutMeta::from_cursor(&initial_aligned.cursor);
        let mut aligned_snapshot = Some(*initial_aligned);
        while let Some(row) = replay.step(&self.program, &self.replay, None)? {
            let (output_len, panicked) = replay.output_state();
            let port_cursor = port_start
                .checked_add(replay.port_cursor())
                .ok_or(SegmentError::Geometry)?;
            let post_cursor = post_start
                .checked_add(replay.post_consumed())
                .ok_or(SegmentError::Geometry)?;
            let current_meta = CutMeta {
                pc: replay.pc(),
                row: replay.row(),
                tape_cursor: replay.tape_cursor(),
                word_zero: replay.word_zero(),
                output_len,
                panicked,
                port_cursor,
                post_cursor,
            };
            let current = Stride::FULL
                .is_text_pc(row.row.next_pc())
                .then_some(current_meta);
            let undo_reg1 = row
                .row
                .registers()
                .rd
                .filter(|write| write.register != 0)
                .map_or((0, 0), |write| (write.register, write.pre_value));
            let undo_reg2 = match (row.gf_pair, row.row.registers().rd) {
                (Some(pair), Some(write)) if write.register != 0 && write.register < 32 => {
                    (write.register + 1, pair.rd_hi_pre)
                }
                _ => (0, 0),
            };
            let boundary = BoundaryReplay {
                regs: std::ptr::from_ref(replay.regs()),
                port_origin,
                aligned_meta,
                aligned_snapshot,
                undo_reg1,
                undo_reg2,
                current,
            };
            if let Err(error) = on_row(row, &boundary) {
                return Ok(Err(error));
            }
            if let Some(meta) = current {
                aligned_meta = meta;
                aligned_snapshot = None;
            } else if aligned_snapshot.is_none() {
                aligned_snapshot = Some(boundary.materialize_aligned());
            }
        }
        replay.finish()?;
        Ok(Ok(()))
    }

    fn replay_io<E>(
        &self,
        fragment: Fragment<'_>,
        output: OutputReplay<'_>,
        port_start: u64,
        post_start: u64,
        expected: Option<&ReplayCursor>,
        mut on_row: impl FnMut(BoundaryRow, ReplayCursor) -> Result<(), E>,
    ) -> Result<Result<(), E>, SegmentError> {
        let mut cursor = ReplayCursor {
            checkpoint: fragment.entry,
            output_len: output.len,
            panicked: output.panicked,
            port_cursor: port_start,
            post_cursor: post_start,
        };
        let mut state = ReplayState::new();
        let mut replay = self.begin::<true>(&mut state, fragment, Some(output))?;
        while let Some(row) = replay.step(&self.program, &self.replay, None)? {
            cursor.checkpoint = replay.checkpoint();
            (cursor.output_len, cursor.panicked) = replay.output_state();
            cursor.port_cursor = port_start
                .checked_add(replay.port_cursor())
                .ok_or(SegmentError::Geometry)?;
            cursor.post_cursor = post_start
                .checked_add(replay.post_consumed())
                .ok_or(SegmentError::Geometry)?;
            if let Err(error) = on_row(row, cursor) {
                return Ok(Err(error));
            }
        }
        if expected.is_some_and(|expected| *expected != cursor) {
            return Err(SegmentError::ExitMismatch {
                row: cursor.checkpoint.row,
            });
        }
        replay.finish()?;
        Ok(Ok(()))
    }
}

impl BoundaryReplay {
    fn copy_live_regs(&self) -> [u64; 32] {
        // SAFETY: `self.regs` points to `ReplayState.cpu.x`, which stays live and
        // immutable for the entire synchronous duration of `on_row`.
        let live = unsafe { &*self.regs };
        let mut registers = [0; 32];
        registers.copy_from_slice(&live[1..33]);
        registers
    }

    fn materialize_aligned(&self) -> CutPoint {
        if let Some(snapshot) = self.aligned_snapshot {
            return snapshot;
        }
        let mut registers = self.copy_live_regs();
        for (reg, pre) in [self.undo_reg1, self.undo_reg2] {
            if (1..=32).contains(&reg) {
                registers[usize::from(reg - 1)] = pre;
            }
        }
        self.aligned_meta.into_point(registers, self.port_origin)
    }

    #[cfg(test)]
    fn current(&self) -> Option<CutPoint> {
        self.current
            .map(|meta| meta.into_point(self.copy_live_regs(), self.port_origin))
    }

    /// Captures the aligned replay position without copying RAM.
    pub fn cut_at(&self, row: u64) -> Result<CutPoint, SegmentError> {
        if let Some(meta) = self.current {
            if meta.row == row {
                return Ok(meta.into_point(self.copy_live_regs(), self.port_origin));
            }
        }
        if self.aligned_meta.row == row {
            return Ok(self.materialize_aligned());
        }
        Err(SegmentError::Geometry)
    }
}

impl BoundaryVersions<'_> {
    /// Replays one segment from the detached slab while borrowing live memory.
    #[expect(
        clippy::too_many_arguments,
        reason = "replays one detached segment with its saved entry state and slab origins"
    )]
    pub fn replay_detached_segment<E>(
        &self,
        expander: &FragmentExpander,
        data: &SegmentData,
        segment: &Segment,
        start: SegmentStart,
        port_origin: u64,
        post_origin: u64,
        on_row: impl FnMut(BoundaryRow, &BoundaryReplay) -> Result<(), E>,
    ) -> Result<Result<(), E>, SegmentError> {
        let _span = info_span!("trace.boundary").entered();
        if segment.entry != start.entry || segment.exit != start.entry + 1 {
            return Err(SegmentError::Geometry);
        }
        let fragment = Fragment::from_segment(segment, data)?;
        let post = data
            .ports
            .get(segment.port_start as usize)
            .map_or(data.post_words.len() as u64, |port| port.post_start);
        let aligned = CutPoint {
            port_origin,
            cursor: ReplayCursor {
                checkpoint: fragment.entry,
                output_len: start.output_len,
                panicked: start.panicked,
                port_cursor: port_origin + segment.port_start,
                post_cursor: post_origin + post,
            },
        };
        expander.replay_boundary_rows(
            fragment,
            OutputReplay {
                layout: &self.memory.jolt_device.memory_layout,
                protected: self.memory.source_protected_words.as_ref(),
                len: start.output_len,
                panicked: start.panicked,
            },
            &aligned,
            on_row,
        )
    }

    /// Rewinds RAM to the cut using the suffix containing the boundary segment's tape.
    pub fn publish(&mut self, point: &CutPoint, tape: &[u64]) -> Result<CutState, SegmentError> {
        self.publish_cursor(&point.cursor, tape)
    }

    /// Rewinds RAM to an aligned replay cursor using the suffix containing the boundary segment's tape.
    pub fn publish_cursor(
        &mut self,
        cursor: &ReplayCursor,
        tape: &[u64],
    ) -> Result<CutState, SegmentError> {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.publications += 1);
        let row = cursor.checkpoint.row;
        let (previous_row, previous) = self.version.as_ref().ok_or(SegmentError::Geometry)?;
        if row < *previous_row {
            return Err(SegmentError::Geometry);
        }
        let offset = cursor
            .checkpoint
            .tape_cursor
            .checked_sub(self.tape_origin)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(SegmentError::Geometry)?;
        let omitted = self
            .tape_words
            .checked_sub(tape.len())
            .filter(|&omitted| {
                (omitted..=self.tape_words).contains(&offset)
                    && self
                        .undo
                        .last()
                        .is_none_or(|store| store.tape_index < self.tape_words)
            })
            .ok_or(SegmentError::Geometry)?;
        let later = &self.undo[self.undo.partition_point(|store| store.tape_index < offset)..];
        let pages = &self.dirty.pages;
        let ram = info_span!("trace.cut_wait", dirty_pages = pages.len()).in_scope(|| {
            previous.refresh_at(
                self.memory,
                self.lowest_address,
                pages,
                later
                    .iter()
                    .rev()
                    .map(|store| (store.word, tape[store.tape_index - omitted])),
            )
        });
        self.dirty.clear();
        for store in later {
            self.dirty.mark(store.word);
        }
        if let Some(observer) = self.footprint.upgrade() {
            if let Ok(mut state) = observer.lock() {
                // The split tail shares its endpoints, counts and tape across cuts.
                // Allow one port and post-word per tape word, plus each cut's checkpoint.
                let bytes = self.slab_bytes.take().map_or(0, |slab| {
                    let per_word = size_of::<PortRecord>() + 2 * size_of::<u64>();
                    slab.saturating_add(tape.len().saturating_mul(per_word))
                });
                state.publish(Some(&ram), bytes.saturating_add(size_of::<Checkpoint>()));
            }
        }
        *self.version = Some((row, ram.clone()));
        Ok(CutState {
            port_cursor: cursor.port_cursor,
            post_cursor: cursor.post_cursor,
            checkpoint: cursor.checkpoint,
            output_len: cursor.output_len,
            panicked: cursor.panicked,
            ram,
        })
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::super::super::{ram_version::PAGE_WORDS, SEGMENT_ROWS};
    use super::super::{RecordDomains, SourceTracerBackend};
    use super::*;
    use binary_jolt_arith::{family::capacity::RecordType, MemoryCall};
    use binary_jolt_isa::{BinaryJoltExtension, KeccakCall, Profile};
    use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
    use jolt_program::execution::{JoltProgram, TraceInputs};
    use jolt_riscv::JOLT_SUCCESS_WORD;
    use rayon::prelude::ParallelIterator;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    fn program(words: &[u32]) -> JoltProgram {
        JoltProgram::from_elf_bytes(build_elf64(words, &[], StrtabOrder::GnuLd))
    }

    fn inputs() -> TraceInputs {
        TraceInputs {
            memory_config: MemoryConfig {
                max_input_size: 0,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                max_output_size: 256,
                program_size: Some(8192),
                stack_size: 4096,
                heap_size: 1 << 17,
            },
            ..TraceInputs::default()
        }
    }

    // keep: (c) A halt latches after the last source row, even on the segment limit.
    #[test]
    fn detached_replay_retains_the_pre_halt_cursor() -> Result<(), SegmentError> {
        let call = KeccakCall::KeccakF;
        let mut backend = SourceTracerBackend::default()
            .with_profile(Profile::RV64I.with(BinaryJoltExtension::Xkeccak));
        let next = RAM_START_ADDRESS + 4 * SEGMENT_ROWS as u64;
        let sites = [RAM_START_ADDRESS, next, next + 8];
        backend.port_calls = Some(sites.map(|pc| (pc, MemoryCall::Keccak(call))).to_vec());
        for (halt, effect) in [
            (0x0010_0073, TerminalEffect::Ebreak),
            (JOLT_SUCCESS_WORD, TerminalEffect::Success),
        ] {
            for len in [3, SEGMENT_ROWS] {
                let mut words = vec![0x13; SEGMENT_ROWS + len];
                for pc in sites {
                    words[((pc - RAM_START_ADDRESS) / 4) as usize] = call.word();
                }
                words.push(halt);
                let domains = RecordDomains::new(
                    sites.map(|pc| (pc, Some(0))).to_vec(),
                    std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
                    3,
                )?;
                let mut input = inputs();
                input.memory_config.program_size = Some(1 << 14);
                let mut scout =
                    backend.start_checkpoint_scout(&program(&words), input, domains, None)?;
                scout
                    .execution
                    .cpu
                    .write_register(10, scout.lowest_address as i64);
                let initial = scout.cursor();
                let first = scout.next_observed(|_| {})?.unwrap();
                let head = scout.take_data();
                let start = scout.cursor();
                let segment = scout
                    .next_observed(|step| {
                        let row = step.row - start.checkpoint.row;
                        let calls = 1 + u64::from(row >= 3);
                        assert_eq!(step.counts, [calls, 0, 0]);
                        assert_eq!(step.census.tape_words, calls * 25);
                        assert_eq!(step.port_extent, 25);
                        assert_eq!(step.call.is_some(), matches!(row, 1 | 3));
                    })?
                    .unwrap();
                let end = scout.cursor();
                let context = scout.replay_context();
                let mut device = scout.device().clone();
                let mut data = scout.take_data();
                drop(scout);
                context.replay(
                    Fragment::from_segment(&first, &head)?,
                    initial,
                    start,
                    |_, _| Ok::<_, SegmentError>(()),
                )?;
                assert_eq!(data.tape_origin, 25);
                assert_eq!(
                    (end.checkpoint.row, end.checkpoint.tape_cursor),
                    ((SEGMENT_ROWS + len) as u64, 75)
                );
                assert_eq!(
                    (end.port_cursor, end.post_cursor, end.output_len),
                    (3, 75, 200)
                );
                assert!(!end.panicked);
                assert_eq!(device.panic, effect == TerminalEffect::Ebreak);
                let mut split = None;
                context.replay(
                    Fragment::from_segment(&segment, &data)?,
                    start,
                    end,
                    |_, cursor| {
                        assert!(!cursor.panicked);
                        if cursor.checkpoint.row == start.checkpoint.row + 1 {
                            split = Some(cursor);
                        }
                        Ok::<_, SegmentError>(())
                    },
                )?;
                let split = split.unwrap();
                assert_ne!(split.checkpoint.word_zero, 0);
                assert_eq!((split.port_cursor, split.post_cursor), (2, 50));
                data.checkpoints.push(split.checkpoint);
                for (a, b, left, right) in [(0, 2, start, split), (2, 1, split, end)] {
                    let half = Fragment::from_checkpoints(
                        a,
                        b,
                        left.port_cursor - start.port_cursor..right.port_cursor - start.port_cursor,
                        &data,
                    )?;
                    context.replay(half, left, right, |_, _| Ok::<_, SegmentError>(()))?;
                }
                data.ports[0].post_start += 1;
                let stale = Fragment::from_segment(&segment, &data)?;
                assert!(context
                    .replay(stale, start, end, |_, _| Ok::<_, SegmentError>(()))
                    .is_err());
                assert!(context.validate_terminal(split, effect, &device).is_err());
                context.validate_terminal(end, effect, &device)?;
                let latched = ReplayCursor {
                    panicked: true,
                    ..end
                };
                assert!(context.validate_terminal(latched, effect, &device).is_err());
                device.outputs[0] ^= 1;
                assert!(context.validate_terminal(end, effect, &device).is_err());
            }
        }
        Ok(())
    }

    // keep: (c) The port descriptors and guest length fix all four slab limits independently.
    #[test]
    fn checkpoint_limits_stop_before_storage_grows() -> Result<(), SegmentError> {
        let call = KeccakCall::KeccakF;
        let mut backend = SourceTracerBackend::default()
            .with_profile(Profile::RV64I.with(BinaryJoltExtension::Xkeccak));
        backend.port_calls = Some(vec![(RAM_START_ADDRESS, MemoryCall::Keccak(call))]);
        let guest = program(&[call.word(), JOLT_SUCCESS_WORD]);
        let domains = || {
            RecordDomains::new(
                vec![(RAM_START_ADDRESS, Some(0))],
                std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
                3,
            )
        };
        for [segments, tape, ports, post] in [
            [0, 25, 1, 25],
            [1, 24, 1, 25],
            [1, 25, 0, 25],
            [1, 25, 1, 24],
            [1, 25, 1, 25],
        ] {
            let mut scout = backend.start_checkpoint_scout(&guest, inputs(), domains()?, None)?;
            scout
                .execution
                .cpu
                .write_register(10, scout.lowest_address as i64);
            scout.reserve(segments, tape, ports, post)?;
            let result = scout.next_transitions(false, 25, |_| {});
            if [segments, tape, ports, post] == [1, 25, 1, 25] {
                assert!(result?.is_some());
                assert!(scout.next_guest()?.is_none());
                assert_eq!(scout.terminal(), Some(TerminalEffect::Success));
            } else {
                assert!(matches!(result, Err(SegmentError::Capacity)));
            }
            let data = scout.data();
            assert!(data.tape.len() <= tape && data.ports.len() <= ports);
            assert!(data.post_words.len() <= post && data.record_counts.len() <= segments * 3);
        }
        Ok(())
    }

    // keep: (c) Rewrites and a high-word clear on saturated RAM change only the emitted histogram.
    #[test]
    fn checkpoint_only_scout_never_versions_writable_pages() -> Result<(), SegmentError> {
        let layout = MemoryLayout::try_new(&inputs().memory_config)?;
        let lowest = layout.get_lowest_address();
        let page_bytes = 8 * PAGE_WORDS;
        let pages = (layout.heap_end - lowest).div_ceil(page_bytes);
        let addresses: Vec<_> = (1..=pages)
            .map(|page| (lowest + page * page_bytes).min(layout.heap_end) - 8)
            .collect();
        let sd = |base: u32, value: u32| (value << 20) | (base << 15) | 0x3023;
        let stores: Vec<_> = (10..10 + pages as u32).map(|base| sd(base, 9)).collect();
        let mut words = stores.clone();
        words.resize(SEGMENT_ROWS - 1, 0x13);
        words.push(sd(8, 9));
        words.extend(stores);
        words.extend([
            sd(10, 0),
            sd(10, 9),
            sd(8, 9),
            sd(9 + pages as u32, 0),
            JOLT_SUCCESS_WORD,
        ]);
        let guest = program(&words);
        let backend = SourceTracerBackend::default().with_misaligned_accesses(true);
        let domains = || {
            RecordDomains::new(
                Vec::new(),
                std::array::from_fn(|i| u8::from(i >= RecordType::LOAD_CLASSES)),
                2,
            )
        };
        let _ = VersionCounts::take();
        let mut cpu = backend.start_scout(&guest, inputs(), domains()?)?;
        assert_eq!(VersionCounts::take().trackers, 1);
        let mut scout = backend.start_checkpoint_scout(&guest, inputs(), domains()?, None)?;
        for machine in [&mut cpu.execution.cpu, &mut scout.execution.cpu] {
            machine.write_register(8, (layout.heap_end - 12) as i64);
            machine.write_register(9, -1);
            for (i, &address) in addresses.iter().enumerate() {
                machine.write_register(i + 10, address as i64);
            }
        }
        let mut deltas = Vec::new();
        while let Some(segment) = scout.next_observed(|_| {})? {
            assert_eq!(segment.census.straddles, 1);
            if deltas.len() == 1 {
                let bucket = (PAGE_WORDS - 1).bit_width() as usize;
                assert_eq!(segment.census.nonzero_delta[bucket], 0);
                assert_eq!(scout.minimum()[bucket], -1);
                assert_ne!(scout.touched() & (1_u128 << bucket), 0);
                assert_eq!(scout.single_words(), pages + 3);
            }
            deltas.push(segment.census.nonzero_delta);
        }
        drop(scout);
        assert_eq!(VersionCounts::take(), VersionCounts::default());
        assert_eq!(deltas.len(), 2);
        let histogram = |ram: &RamVersion| {
            let mut bins = [0_i64; 65];
            for (word, _) in ram.nonzero_words() {
                bins[word.bit_width() as usize] += 1;
            }
            bins
        };
        let mut expected = histogram(&cpu.cut_state().ram);
        for (i, delta) in deltas.into_iter().enumerate() {
            let segment = cpu.next_segment()?.unwrap();
            assert_eq!(cpu.capture.dirty.pages.len(), pages as usize);
            let mut cut = None;
            cpu.replay_boundary(&segment, |_, boundary| {
                cut = boundary.current();
                Ok::<_, SegmentError>(())
            })??;
            let (data, mut versions) = cpu.take_boundary_data();
            let ram = versions.publish(&cut.unwrap(), &data.tape)?.ram;
            let _ = cpu.final_ram(1).count();
            for (n, change) in expected.iter_mut().zip(delta) {
                *n += change;
            }
            assert_eq!(expected, histogram(&ram));
            assert_eq!(
                ram.nonzero_extent(),
                (layout.heap_end - lowest) / 8 - i as u64
            );
        }
        let counters = VersionCounts::take();
        assert_eq!(
            (
                counters.initial,
                counters.publications,
                counters.final_scans
            ),
            (1, 2, 2)
        );
        assert!(counters.versions > 0 && counters.copies > 0 && counters.refreshes > 0);
        assert!(counters.undo > 0 && counters.marks >= counters.undo);
        Ok(())
    }
}
