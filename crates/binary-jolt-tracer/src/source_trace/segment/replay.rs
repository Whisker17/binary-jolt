use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{GfPairWords, PortCycle, PortWords, SecondWord, SourceTraceRow};
use common::{jolt_device::MemoryLayout, protected_words::ProtectedWords};
use jolt_riscv::{RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite};

use super::super::{port_scratch, ram::protected_word, SourceCpu, SourceProgram};
use super::{range, Checkpoint, Fragment, PortRecord, SegmentError, SEGMENT_ROWS};

mod exec;
mod live;
pub(in crate::source_trace) use exec::{compile_replay_slice, ReplayInst};
use exec::{step_mini, SteppedRow, HAS_RD, HAS_RS1, HAS_RS2, RAM_READ, RAM_WRITE};
pub(in crate::source_trace) use live::run_live_mode;

impl Checkpoint {
    pub(super) fn capture(cpu: &SourceCpu, tape_cursor: u64, word_zero: u64) -> Self {
        Self {
            registers: std::array::from_fn(|index| cpu.x[index + 1] as u64),
            pc: cpu.read_pc(),
            row: cpu.trace_len as u64,
            tape_cursor,
            word_zero,
        }
    }

    #[inline]
    pub(super) fn install(&self, cpu: &mut MiniCpu, row: usize, panicked: bool) {
        cpu.x[0] = 0;
        cpu.x[1..33].copy_from_slice(&self.registers);
        cpu.pc = self.pc;
        cpu.trace_len = row;
        cpu.panicked = panicked;
    }
}

pub struct BoundaryRow {
    pub row: SourceTraceRow,
    pub second_word: Option<SecondWord>,
    pub port: Option<PortCycle>,
    pub gf_pair: Option<GfPairWords>,
}

/// Rare non-scalar sidecar emitted by a straddling access, port call, or GF128 op.
pub enum ExpandEvent {
    Second(SecondWord),
    Port(PortCycle),
    GfPair(GfPairWords),
}

/// Lightweight stepped instruction state for direct column expansion without
/// packing `SourceTraceRow` or re-indexing bytecode by PC.
pub struct ExpandStep {
    pub instruction_index: u32,
    pub has_event: bool,
    pub rs1_value: u64,
    pub rs2_value: u64,
    pub rd_pre_value: u64,
    pub rd_post_value: u64,
    pub ram_address: u64,
    pub ram_pre_value: u64,
    pub ram_post_value: u64,
    pub next_pc: u64,
    pub word_zero: u64,
}

#[derive(Clone, Copy)]
pub(super) struct MiniCpu {
    pub(super) x: [u64; 33],
    pub(super) pc: u64,
    pub(super) trace_len: usize,
    pub(super) panicked: bool,
}

impl Default for MiniCpu {
    fn default() -> Self {
        Self {
            x: [0; 33],
            pc: 0,
            trace_len: 0,
            panicked: false,
        }
    }
}

impl MiniCpu {
    #[inline]
    fn capture(&self, tape_cursor: u64, word_zero: u64) -> Checkpoint {
        let mut registers = [0; 32];
        registers.copy_from_slice(&self.x[1..33]);
        Checkpoint {
            registers,
            pc: self.pc,
            row: self.trace_len as u64,
            tape_cursor,
            word_zero,
        }
    }
}

/// Reusable 288-byte CPU and port scratch kept across fragments in one worker.
pub struct ReplayState {
    cpu: MiniCpu,
    scratch: [PortWords; 3],
    pub(super) event: Option<ExpandEvent>,
}

impl Default for ReplayState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplayState {
    pub fn new() -> Self {
        Self {
            cpu: MiniCpu::default(),
            scratch: port_scratch(0),
            event: None,
        }
    }
}

pub(super) struct FragmentReplay<'a, 's, const IO: bool> {
    state: &'s mut ReplayState,
    memory: TapeReplay<'a, IO>,
    exit: Checkpoint,
    port_end: u64,
}

impl<'a, 's, const IO: bool> FragmentReplay<'a, 's, IO> {
    pub(super) fn new(
        state: &'s mut ReplayState,
        fragment: Fragment<'a>,
        word_zero_address: u64,
        longest_unaligned_run: usize,
        io: Option<OutputReplay<'a>>,
    ) -> Result<Self, SegmentError> {
        let Fragment {
            entry,
            exit,
            tape,
            ports,
            post_words,
        } = fragment;
        let row = usize::try_from(entry.row).map_err(|_| SegmentError::Geometry)?;
        let rows = exit
            .row
            .checked_sub(entry.row)
            .and_then(|rows| usize::try_from(rows).ok())
            .filter(|&rows| rows <= SEGMENT_ROWS + longest_unaligned_run)
            .ok_or(SegmentError::Geometry)?;
        let _ = row.checked_add(rows).ok_or(SegmentError::Geometry)?;
        if entry.tape_cursor.checked_add(tape.len() as u64) != Some(exit.tape_cursor) {
            return Err(SegmentError::Geometry);
        }

        let panicked = io.as_ref().is_some_and(|io| io.panicked);
        entry.install(&mut state.cpu, row, panicked);
        Ok(Self {
            state,
            memory: TapeReplay {
                tape,
                ports,
                post_words,
                post_start: ports.first().map_or(0, |port| port.post_start),
                post_consumed: 0,
                word_zero_address,
                word_zero: entry.word_zero,
                io,
            },
            exit,
            port_end: ports.len() as u64,
        })
    }

    #[inline(always)]
    fn step_raw(
        &mut self,
        program: &SourceProgram,
        replay: &[ReplayInst],
        records: Option<&mut ExecutionRecords>,
    ) -> Result<Option<SteppedRow>, SegmentError> {
        if self.state.cpu.trace_len as u64 == self.exit.row {
            return Ok(None);
        }
        let stepped = step_mini::<IO>(
            program,
            replay,
            &mut self.state.cpu,
            &mut self.memory,
            &mut self.state.scratch,
            &mut self.state.event,
            records,
        )?;
        Ok(Some(stepped.ok_or(SegmentError::ExitMismatch {
            row: self.exit.row,
        })?))
    }

    #[inline]
    pub(super) fn step(
        &mut self,
        program: &SourceProgram,
        replay: &[ReplayInst],
        records: Option<&mut ExecutionRecords>,
    ) -> Result<Option<BoundaryRow>, SegmentError> {
        let Some(step) = self.step_raw(program, replay, records)? else {
            return Ok(None);
        };
        let inst = replay[step.index as usize];
        let registers = RegisterState {
            rs1: (inst.flags & HAS_RS1 != 0).then_some(RegisterRead {
                register: inst.rs1,
                value: step.rs1_value,
            }),
            rs2: (inst.flags & HAS_RS2 != 0).then_some(RegisterRead {
                register: inst.rs2,
                value: step.rs2_value,
            }),
            rd: (inst.flags & HAS_RD != 0).then_some(RegisterWrite {
                register: inst.rd,
                pre_value: step.rd_pre_value,
                post_value: step.rd_post_value,
            }),
        };
        let ram_access = match step.ram_kind {
            RAM_READ => RamAccess::Read(RamRead {
                address: step.ram_address,
                value: step.ram_pre_value,
            }),
            RAM_WRITE => RamAccess::Write(RamWrite {
                address: step.ram_address,
                pre_value: step.ram_pre_value,
                post_value: step.ram_post_value,
            }),
            _ => RamAccess::NoOp,
        };
        let (second_word, port, gf_pair) = if step.has_event {
            match self.state.event.take() {
                Some(ExpandEvent::Second(second)) => (Some(second), None, None),
                Some(ExpandEvent::Port(port)) => (None, Some(port), None),
                Some(ExpandEvent::GfPair(gf)) => (None, None, Some(gf)),
                None => (None, None, None),
            }
        } else {
            (None, None, None)
        };
        Ok(Some(BoundaryRow {
            row: SourceTraceRow::new(step.index, step.pc, step.next_pc, registers, ram_access),
            second_word,
            port,
            gf_pair,
        }))
    }

    #[inline(always)]
    pub(super) fn step_expand(
        &mut self,
        program: &SourceProgram,
        replay: &[ReplayInst],
        records: Option<&mut ExecutionRecords>,
    ) -> Result<Option<ExpandStep>, SegmentError> {
        let word_zero = self.memory.word_zero;
        let Some(step) = self.step_raw(program, replay, records)? else {
            return Ok(None);
        };
        Ok(Some(ExpandStep {
            instruction_index: step.index,
            has_event: step.has_event,
            rs1_value: step.rs1_value,
            rs2_value: step.rs2_value,
            rd_pre_value: step.rd_pre_value,
            rd_post_value: step.rd_post_value,
            ram_address: step.ram_address,
            ram_pre_value: step.ram_pre_value,
            ram_post_value: step.ram_post_value,
            next_pc: step.next_pc,
            word_zero,
        }))
    }

    #[inline(always)]
    pub(super) fn take_event(&mut self) -> Option<ExpandEvent> {
        self.state.event.take()
    }

    #[inline(always)]
    pub(super) fn regs(&self) -> &[u64; 33] {
        &self.state.cpu.x
    }

    #[inline(always)]
    pub(super) fn pc(&self) -> u64 {
        self.state.cpu.pc
    }

    #[inline(always)]
    pub(super) fn row(&self) -> u64 {
        self.state.cpu.trace_len as u64
    }

    #[inline(always)]
    pub(super) fn tape_cursor(&self) -> u64 {
        self.exit.tape_cursor - self.memory.tape.len() as u64
    }

    #[inline]
    pub(super) fn checkpoint(&self) -> Checkpoint {
        let cursor = self.tape_cursor();
        self.state.cpu.capture(cursor, self.memory.word_zero)
    }

    #[inline]
    pub(super) fn word_zero(&self) -> u64 {
        self.memory.word_zero
    }

    #[inline]
    pub(super) fn rows_left(&self) -> usize {
        (self.exit.row - self.state.cpu.trace_len as u64) as usize
    }

    #[inline]
    pub(super) fn port_cursor(&self) -> u64 {
        self.port_end - self.memory.ports.len() as u64
    }

    #[inline]
    pub(super) fn post_consumed(&self) -> u64 {
        self.memory.post_consumed
    }

    #[inline]
    pub(super) fn output_state(&self) -> (usize, bool) {
        let len = self.memory.io.as_ref().map_or(0, |io| io.len);
        (len, self.state.cpu.panicked)
    }

    pub(super) fn finish(self) -> Result<(), SegmentError> {
        if !self.memory.ports.is_empty() || self.checkpoint() != self.exit {
            return Err(SegmentError::ExitMismatch { row: self.exit.row });
        }
        Ok(())
    }
}

pub(super) struct OutputReplay<'a> {
    pub layout: &'a MemoryLayout,
    pub protected: Option<&'a ProtectedWords>,
    pub len: usize,
    pub panicked: bool,
}

impl OutputReplay<'_> {
    pub(super) fn store(&mut self, first: u64, last: u64) {
        let first = first.max(self.layout.output_start);
        let last = last.min(self.layout.output_end.saturating_sub(1));
        let written = (first..=last)
            .rev()
            .find(|&address| !protected_word(self.layout, self.protected, address));
        if let Some(last) = written {
            self.len = self.len.max((last - self.layout.output_start) as usize + 1);
        }
    }
}

pub(super) struct TapeReplay<'a, const IO: bool> {
    pub(super) tape: &'a [u64],
    pub(super) ports: &'a [PortRecord],
    pub(super) post_words: &'a [u64],
    pub(super) post_start: u64,
    pub(super) post_consumed: u64,
    pub(super) word_zero_address: u64,
    pub(super) word_zero: u64,
    pub(super) io: Option<OutputReplay<'a>>,
}

impl<const IO: bool> TapeReplay<'_, IO> {
    #[inline(always)]
    pub(super) fn word(&mut self) -> Result<u64, SegmentError> {
        let (&word, rest) = self.tape.split_first().ok_or(SegmentError::TapeExhausted)?;
        self.tape = rest;
        Ok(word)
    }

    #[inline(always)]
    pub(super) fn note_write(&mut self, write: RamWrite) {
        if write.address == self.word_zero_address {
            self.word_zero = write.post_value;
        }
    }

    pub(super) fn port_output(
        &mut self,
        row: u64,
        count: usize,
    ) -> Result<[u64; 32], SegmentError> {
        let error = SegmentError::PortOutput { row };
        let (record, rest) = self
            .ports
            .split_first()
            .ok_or(SegmentError::PortOutput { row })?;
        let end = record.post_start.checked_add(record.post_count);
        let mut output = [0; 32];
        let Some(end) = end.filter(|_| record.cycle == row && record.post_count == count as u64)
        else {
            return Err(error);
        };
        let words = range(self.post_words, record.post_start..end)
            .map_err(|_| SegmentError::PortOutput { row })?;
        output
            .get_mut(..count)
            .ok_or(SegmentError::PortOutput { row })?
            .copy_from_slice(words);
        if IO {
            if self.post_start.checked_add(self.post_consumed) != Some(record.post_start) {
                return Err(error);
            }
            self.post_consumed = end.checked_sub(self.post_start).ok_or(error)?;
        }
        self.ports = rest;
        Ok(output)
    }
}
