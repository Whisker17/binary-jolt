//! Fixed-width segment data shared by the scout and fragment expansion.

use std::ops::Range;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_isa::{
    PortWords, SecondWord, SourceExecutionError, SourceTraceError, SourceTraceRow,
};
use jolt_program::execution::ExecutionDimensions;
use jolt_riscv::{RamAccess, SourceInstructionKind as Kind};

use super::{port_scratch, CallRecords, SourceCpu, SourceProgram};
#[cfg(feature = "transpile-experimental")]
use crate::transpile::TranspileError;
use common::jolt_device::MemoryLayoutError;
use step::Live;
pub(crate) use step::StepMemory;
use thiserror::Error;

pub(super) mod ram_version;
pub(super) mod replay;
mod scout;
pub(super) mod step;

pub use ram_version::RamVersion;
use ram_version::ScheduleMemory;
#[cfg(any(test, feature = "test-utils"))]
pub use ram_version::VersionCounts;
#[cfg(feature = "test-utils")]
pub use ram_version::{watch_allocations, CountingAllocator};
#[cfg(feature = "transpile-experimental")]
pub(crate) use ram_version::{DirtyPages, PAGE_WORDS};
pub use replay::{BoundaryRow, ExpandEvent, ExpandStep, ReplayState};
#[cfg(feature = "transpile-experimental")]
pub(crate) use scout::CallCounts;
pub use scout::{
    copy_zeroed_bits, BoundaryReplay, BoundaryVersions, CheckpointScout, ColumnBuffers, ColumnRows,
    CutState, ExpanderIdentity, FragmentExpander, ReplayContext, ReplayCursor, Scout,
    ScoutFootprint, ScoutProducer, ScoutState, SegmentStart, SegmentUndo, StepPrefix,
    StreamingColumns,
};

pub const SEGMENT_ROWS: usize = 1 << 10;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checkpoint {
    pub registers: [u64; 32],
    pub pc: u64,
    pub row: u64,
    pub tape_cursor: u64,
    pub word_zero: u64,
}

const _: () = assert!(size_of::<Checkpoint>() == 36 * size_of::<u64>());

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Indices into the checkpoint array. The exit is the next segment's entry.
    pub entry: u64,
    pub exit: u64,
    pub port_start: u64,
    pub port_end: u64,
    pub census: Census,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Census {
    pub rows: u64,
    pub ports: u64,
    pub straddles: u64,
    pub tape_words: u64,
    pub highest_word: u64,
    /// Start of this segment's counts in `SegmentData::record_counts`.
    pub record_start: u64,
    pub nonzero_delta: [i64; 65],
}

impl Default for Census {
    fn default() -> Self {
        Self {
            rows: 0,
            ports: 0,
            straddles: 0,
            tape_words: 0,
            highest_word: 0,
            record_start: 0,
            nonzero_delta: [0; 65],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortRecord {
    pub cycle: u64,
    pub post_start: u64,
    pub post_count: u64,
}

#[derive(Default)]
pub struct SegmentData {
    pub checkpoints: Vec<Checkpoint>,
    pub tape: Vec<u64>,
    /// Absolute cursor of the first word in the current tape slab.
    pub tape_origin: u64,
    pub ports: Vec<PortRecord>,
    pub post_words: Vec<u64>,
    pub record_counts: Vec<u64>,
}

impl SegmentData {
    /// Clears all slab vectors while preserving their heap allocations for reuse.
    pub fn clear_retaining_capacity(&mut self) {
        self.checkpoints.clear();
        self.tape.clear();
        self.tape_origin = 0;
        self.ports.clear();
        self.post_words.clear();
        self.record_counts.clear();
    }

    /// Heap bytes reserved by this segment slab's vectors.
    pub fn heap_bytes(&self) -> usize {
        let words = self
            .tape
            .capacity()
            .saturating_add(self.post_words.capacity())
            .saturating_add(self.record_counts.capacity());
        let ports = self
            .ports
            .capacity()
            .saturating_mul(size_of::<PortRecord>());
        self.checkpoints
            .capacity()
            .saturating_mul(size_of::<Checkpoint>())
            .saturating_add(ports)
            .saturating_add(words.saturating_mul(size_of::<u64>()))
    }
}

/// One domain per lowered bytecode PC and per straddling (kind, offset) pair. The prover
/// assigns these domain numbers. The scout resolves PCs to source slots once.
#[derive(Clone, PartialEq, Eq)]
pub struct RecordDomains {
    starts: Vec<(u64, Option<u8>)>,
    straddles: [u8; RecordType::STRADDLE_CLASSES],
    count: usize,
}

impl RecordDomains {
    pub fn new(
        starts: Vec<(u64, Option<u8>)>,
        straddles: [u8; RecordType::STRADDLE_CLASSES],
        count: usize,
    ) -> Result<Self, SegmentError> {
        if count > usize::from(u8::MAX) + 1
            || starts
                .iter()
                .filter_map(|&(_, domain)| domain)
                .chain(straddles)
                .any(|domain| usize::from(domain) >= count)
        {
            return Err(SegmentError::Geometry);
        }
        Ok(Self {
            starts,
            straddles,
            count,
        })
    }

    pub fn starts(&self) -> &[(u64, Option<u8>)] {
        &self.starts
    }

    pub const fn straddles(&self) -> [u8; RecordType::STRADDLE_CLASSES] {
        self.straddles
    }

    pub const fn count(&self) -> usize {
        self.count
    }
}

pub struct Fragment<'a> {
    pub entry: Checkpoint,
    pub exit: Checkpoint,
    pub tape: &'a [u64],
    pub ports: &'a [PortRecord],
    pub post_words: &'a [u64],
}

impl<'a> Fragment<'a> {
    /// Takes checkpoint and port indices from a segment or a cut inside it.
    /// Checkpoint rows and tape cursors describe half-open ranges.
    pub fn from_segment(segment: &Segment, data: &'a SegmentData) -> Result<Self, SegmentError> {
        Self::from_checkpoints(
            segment.entry,
            segment.exit,
            segment.port_start..segment.port_end,
            data,
        )
    }

    pub fn from_checkpoints(
        entry: u64,
        exit: u64,
        ports: Range<u64>,
        data: &'a SegmentData,
    ) -> Result<Self, SegmentError> {
        let checkpoint = |index| at(&data.checkpoints, index).copied();
        let entry = checkpoint(entry)?;
        let exit = checkpoint(exit)?;
        let cursor = |cursor: u64| {
            cursor
                .checked_sub(data.tape_origin)
                .ok_or(SegmentError::Geometry)
        };
        Ok(Self {
            entry,
            exit,
            tape: range(
                &data.tape,
                cursor(entry.tape_cursor)?..cursor(exit.tape_cursor)?,
            )?,
            ports: range(&data.ports, ports)?,
            post_words: &data.post_words,
        })
    }
}

#[derive(Debug, Error)]
pub enum SegmentError {
    #[cfg(feature = "transpile-experimental")]
    #[error(transparent)]
    Native(#[from] TranspileError),
    #[error(transparent)]
    Layout(#[from] MemoryLayoutError),
    #[error(transparent)]
    Execution(#[from] SourceExecutionError),
    #[error(transparent)]
    Step(#[from] SourceTraceError),
    #[error("the scout requires a little-endian ELF64 image")]
    ElfEncoding,
    #[error("the scout requires a source profile with four-byte text slots")]
    Compressed,
    #[error("invalid segment or fragment geometry")]
    Geometry,
    #[error("checkpoint scout exhausted the reserved slab")]
    Capacity,
    #[error("fragment tape ended before the source step")]
    TapeExhausted,
    #[error("missing or malformed port output at row {row}")]
    PortOutput { row: u64 },
    #[error("fragment did not reach its exit checkpoint at row {row}")]
    ExitMismatch { row: u64 },
    #[error("there is no current segment to replay")]
    NoSegment,
}

fn at<T>(values: &[T], index: u64) -> Result<&T, SegmentError> {
    let index = usize::try_from(index).map_err(|_| SegmentError::Geometry)?;
    values.get(index).ok_or(SegmentError::Geometry)
}

fn range<T>(values: &[T], range: Range<u64>) -> Result<&[T], SegmentError> {
    let start = usize::try_from(range.start).map_err(|_| SegmentError::Geometry)?;
    let end = usize::try_from(range.end).map_err(|_| SegmentError::Geometry)?;
    values.get(start..end).ok_or(SegmentError::Geometry)
}

/// A halt changes the device latch without producing a source row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalEffect {
    Success,
    Ebreak,
}

impl TerminalEffect {
    fn decode(kind: Kind) -> Option<Self> {
        match kind {
            Kind::JoltSuccess => Some(Self::Success),
            Kind::EBREAK => Some(Self::Ebreak),
            _ => None,
        }
    }

    fn panicked(self, before: bool) -> bool {
        before || self == Self::Ebreak
    }

    #[inline]
    pub(crate) fn latch(cpu: &mut SourceCpu, kind: Kind, record: impl FnOnce(Self, bool)) -> bool {
        let Some(effect) = Self::decode(kind) else {
            return false;
        };
        let panicked = &mut cpu.ram.jolt_device.panic;
        record(effect, *panicked);
        *panicked = effect.panicked(*panicked);
        true
    }
}

pub(crate) trait StepObserver: StepMemory {
    fn after_binary(&self, _pc: u64) -> Result<(), Self::Error> {
        Ok(())
    }
    fn before_port(&self, _pc: u64) -> Result<(), Self::Error> {
        Ok(())
    }
    fn reserve_call<T>(&self, _records: &mut Vec<T>) -> Result<(), Self::Error> {
        Ok(())
    }
    fn row_end(&mut self, _next_pc: u64) {}
    fn terminal(&mut self, _effect: TerminalEffect, _panicked: bool) {}

    #[inline]
    fn halt(&mut self, cpu: &mut SourceCpu, kind: Kind) -> bool {
        TerminalEffect::latch(cpu, kind, |effect, before| self.terminal(effect, before))
    }
}

impl StepObserver for Live {}
impl StepObserver for ScheduleMemory<'_> {}

impl SourceProgram {
    // Keep the shared step inside a trace/chunk loop: outlining it instead adds
    // a stack frame per instruction. Const specialization removes execution-pass row work.
    /// `remaining` is a row budget: execution stops at the first instruction
    /// boundary at or after it, so a memory call is never split.
    #[inline(never)]
    pub(super) fn run_steps_inner<const RECORD: bool>(
        &self,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        record: impl FnMut(SourceTraceRow, Option<SecondWord>),
        calls: Option<&mut CallRecords>,
        remaining: Option<usize>,
        observe: impl FnMut(RamAccess),
    ) -> Result<bool, SourceTraceError> {
        self.run_steps_mode::<RECORD, Live>(
            cpu,
            dimensions,
            record,
            calls,
            remaining,
            observe,
            &mut Live,
            &mut port_scratch(0),
        )
    }

    fn halt_at_pc(&self, cpu: &mut SourceCpu, record: impl FnOnce(TerminalEffect, bool)) -> bool {
        self.table.lookup(cpu.read_pc()).is_some_and(|index| {
            TerminalEffect::latch(cpu, self.instructions[index as usize].kind, record)
        })
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the loop shares the serial, scout and schedule memory modes"
    )]
    pub(crate) fn run_steps_mode<const RECORD: bool, M: StepObserver>(
        &self,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        record: impl FnMut(SourceTraceRow, Option<SecondWord>),
        calls: Option<&mut CallRecords>,
        remaining: Option<usize>,
        observe: impl FnMut(RamAccess),
        memory: &mut M,
        scratch: &mut [PortWords; 3],
    ) -> Result<bool, M::Error> {
        self.step_mode::<RECORD, M>(
            cpu, dimensions, record, calls, remaining, observe, memory, scratch,
        )
    }
}
