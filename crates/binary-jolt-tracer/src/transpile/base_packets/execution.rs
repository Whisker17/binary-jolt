use binary_jolt_isa::GfPairWords;
use binary_jolt_isa::Stride;
use std::{ffi::c_void, mem::size_of, ptr::null_mut, sync::Arc};

use binary_jolt_isa::PortCycle;
use common::constants::RAM_START_ADDRESS;
use jolt_program::execution::TraceOutput;

use super::super::{node::NodeLog, NativeStop, TranspileError, TranspiledProgram, MAX_OVERSHOOT};
use super::{
    cut::{CutData, CutStraddle},
    extension::ExtensionCapture,
    NativeBaseBoundary, NativeBaseCheckpoint, NativeBaseCutCursor, NativeBasePacket,
    NativeBaseProgram, NativeBaseSecondWord,
};
use crate::source_trace::{ram::AccessWidth, InstructionTable, SourceCpu, SourceExecution};

mod inline_calls;
use inline_calls::InlineCalls;
mod segment;
pub use segment::{
    NativeSegmentOptimization, NativeSegmentOptions, NativeSegmentProgram, PreparedSegmentKey,
};

#[repr(C)]
pub(in crate::transpile) struct NativeBaseLog {
    pub(in crate::transpile) common: NodeLog,
    pub(in crate::transpile) next_second: *mut NativeBaseSecondWord,
    pub(in crate::transpile) source_row: usize,
    segment: *mut c_void,
    next_index: *mut u32,
    next_ram: *mut u64,
    next_straddle: *mut CutStraddle,
    lowest: u64,
    // Preloaded packet binaries require a null pointer at this offset.
    _reserved: *mut c_void,
    advice: NativeAdviceView,
    capture: *mut c_void,
}

#[repr(C)]
#[derive(Default)]
struct NativeAdviceView {
    bytes: *const u8,
    start: u64,
    len: u64,
}

const _: () = assert!(size_of::<NativeBaseLog>() == size_of::<NodeLog>() + 96);
const _: () = assert!(size_of::<NativeBaseSecondWord>() == 24);

#[derive(Default)]
struct PacketSlabs {
    old_words: Vec<u64>,
    second_words: Vec<NativeBaseSecondWord>,
    port_calls: Vec<PortCycle>,
    gf_pairs: Vec<GfPairWords>,
    cut: Option<CutData>,
}

pub(super) fn prepare_slab<T>(slab: &mut Vec<T>, window: usize) -> Result<(), TranspileError> {
    slab.clear();
    slab.try_reserve_exact(window)
        .map_err(|error| TranspileError::Allocation(error.to_string()))
}

impl NativeBaseBoundary {
    pub(super) fn capture(cpu: &mut SourceCpu, lowest: u64, source_row: usize) -> Self {
        NativeBaseBoundary {
            source_row,
            adapted_row: source_row,
            pc: cpu.read_pc(),
            registers: std::array::from_fn(|r| cpu.x[r] as u64),
            ram_zero: cpu
                .ram
                .load_observed(lowest, AccessWidth::Doubleword)
                .1
                .value,
        }
    }
}

impl NativeBasePacket {
    pub(super) fn check_capture(&self, ports: bool) -> Result<(), TranspileError> {
        if (self.start.source_row == self.end.source_row
            && !(self.reached_guest_end && self.start == self.end))
            || !Stride::FULL.is_text_pc(self.end.pc)
            || self.end.registers[0] != 0
        {
            return Err(TranspileError::TraceLog("invalid native base boundary"));
        }
        if ports && self.port_counts().is_none() {
            return Err(TranspileError::TraceLog("native fixture counts overflow"));
        }
        Ok(())
    }
}

pub(super) fn check_row_bound(limit: usize) -> Result<(), TranspileError> {
    if limit > usize::MAX / (1 + MAX_OVERSHOOT as usize) {
        return Err(TranspileError::TraceLog("invalid native base row bound"));
    }
    Ok(())
}

impl NativeBaseLog {
    fn new(cpu: &mut SourceCpu, table: &InstructionTable) -> Result<Self, TranspileError> {
        let lowest = cpu.ram.jolt_device.memory_layout.get_lowest_address();
        Ok(Self {
            common: NodeLog::new(cpu, table)?,
            next_second: null_mut(),
            source_row: 0,
            segment: null_mut(),
            next_index: null_mut(),
            next_ram: null_mut(),
            next_straddle: null_mut(),
            lowest,
            _reserved: null_mut(),
            advice: NativeAdviceView::default(),
            capture: null_mut(),
        })
    }

    pub(in crate::transpile) fn loan_advice(&mut self, cpu: &SourceCpu) {
        let device = &cpu.ram.jolt_device;
        let layout = &device.memory_layout;
        let start = layout.untrusted_advice_start;
        let end = layout.untrusted_advice_end.min(RAM_START_ADDRESS);
        // The synchronous native entry only reads these bytes. Its callbacks
        // can change RAM and device outputs but never resize the advice.
        self.advice = NativeAdviceView {
            bytes: device.untrusted_advice.as_ptr(),
            start,
            len: (device.untrusted_advice.len() as u64).min(end.saturating_sub(start)),
        };
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each tape has its own row cursor"
    )]
    fn run_window(
        &mut self,
        native: &TranspiledProgram,
        execution: &mut SourceExecution,
        old_words: &mut Vec<u64>,
        second_words: &mut Vec<NativeBaseSecondWord>,
        cut: &mut CutData,
        calls: &mut InlineCalls<'_, '_, '_>,
        budget: usize,
    ) -> Result<NativeStop, TranspileError> {
        let old = old_words.spare_capacity_mut()[..budget].as_mut_ptr().cast();
        let second = second_words.spare_capacity_mut()[..budget]
            .as_mut_ptr()
            .cast();
        self.common.next = old;
        self.next_second = second;
        let index = cut.indices.spare_capacity_mut()[..budget]
            .as_mut_ptr()
            .cast();
        let ram = cut.ram.spare_capacity_mut()[..budget].as_mut_ptr().cast();
        let straddle = cut.straddles.spare_capacity_mut()[..budget]
            .as_mut_ptr()
            .cast();
        self.next_index = index;
        self.next_ram = ram;
        self.next_straddle = straddle;
        let end = self.source_row + budget;
        let mut delegate = calls.bind();
        self.capture = std::ptr::from_mut(&mut delegate).cast();
        let stop = native.run_base_log(execution, self, budget);
        self.capture = null_mut();
        let stop = stop?;
        // SAFETY: the synchronous kernel emits at most one entry per channel
        // per source row, up to budget, and returns the advanced pointers.
        unsafe {
            old_words.set_len(old_words.len() + self.common.next.offset_from(old) as usize);
            second_words
                .set_len(second_words.len() + self.next_second.offset_from(second) as usize);
            cut.indices
                .set_len(cut.indices.len() + self.next_index.offset_from(index) as usize);
            cut.ram
                .set_len(cut.ram.len() + self.next_ram.offset_from(ram) as usize);
            cut.straddles
                .set_len(cut.straddles.len() + self.next_straddle.offset_from(straddle) as usize);
        }
        if self.source_row != execution.dimensions.trace_length
            || self.source_row > end
            || (matches!(stop, NativeStop::Budget) && self.source_row != end)
        {
            return Err(TranspileError::TraceLog(
                "native base source ordinal diverged",
            ));
        }
        Ok(stop)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Progress {
    Running,
    Finished,
    Failed,
}

/// One live CPU, advice cursor and RAM image for consecutive Base continuations.
/// Keep this session between cuts to resume at the current PC.
pub struct NativeBaseExecution<'p, 'a> {
    producer: &'p NativeBaseProgram<'a>,
    execution: SourceExecution,
    log: NativeBaseLog,
    extensions: ExtensionCapture,
    boundary: NativeBaseBoundary,
    cursor: NativeBaseCutCursor,
    max_source_rows: usize,
    progress: Progress,
}

impl<'p, 'a> NativeBaseExecution<'p, 'a> {
    pub(super) fn new(
        producer: &'p NativeBaseProgram<'a>,
        mut execution: SourceExecution,
        max_source_rows: usize,
    ) -> Result<Self, TranspileError> {
        check_row_bound(max_source_rows)?;
        let cpu = &mut execution.cpu;
        let lowest = cpu.ram.jolt_device.memory_layout.get_lowest_address();
        if producer.plan.lowest_address() != lowest {
            return Err(TranspileError::Identity);
        }
        let log = NativeBaseLog::new(cpu, &execution.program.table)?;
        Ok(Self {
            producer,
            boundary: NativeBaseBoundary::capture(cpu, lowest, log.source_row),
            log,
            execution,
            extensions: ExtensionCapture::default(),
            cursor: NativeBaseCutCursor {
                source_row: 0,
                adapted_row: 0,
                old_words: 0,
                second_words: 0,
            },
            max_source_rows,
            progress: Progress::Running,
        })
    }

    /// Reads the current continuation's registers, PC and RAM word zero.
    /// Cursor counts refer to the last returned packet, or are zero at entry.
    pub fn checkpoint(&self) -> Result<NativeBaseCheckpoint, TranspileError> {
        if self.progress == Progress::Failed {
            return Err(TranspileError::TraceLog("native base execution failed"));
        }
        Ok(NativeBaseCheckpoint::from_boundary(
            &self.boundary,
            self.cursor,
        ))
    }

    /// Advances from the current instruction by at most `window_source_rows`.
    /// A memory call or GF pair that cannot fit remains the next instruction.
    /// If the first operation needs more space, `Buffer` gives the minimum
    /// window for a retry. Other execution errors invalidate the session.
    pub fn next_packet(
        &mut self,
        window_source_rows: usize,
    ) -> Result<Option<NativeBasePacket>, TranspileError> {
        match self.progress {
            Progress::Finished => return Ok(None),
            Progress::Failed => {
                return Err(TranspileError::TraceLog("native base execution failed"));
            }
            Progress::Running => {}
        }
        if window_source_rows == 0 {
            return Err(TranspileError::TraceLog("invalid native base window bound"));
        }
        // An error can leave the live CPU partway through an instruction.
        self.progress = Progress::Failed;
        let packet = match self.capture_window(window_source_rows, &mut PacketSlabs::default()) {
            Err(error @ TranspileError::Buffer { .. }) => {
                self.progress = Progress::Running;
                return Err(error);
            }
            result => result?,
        };
        self.progress = if packet.reached_guest_end {
            Progress::Finished
        } else {
            Progress::Running
        };
        Ok(Some(packet))
    }

    fn capture_window(
        &mut self,
        window_source_rows: usize,
        slabs: &mut PacketSlabs,
    ) -> Result<NativeBasePacket, TranspileError> {
        let start = self.boundary;
        let remaining = self
            .max_source_rows
            .checked_sub(start.source_row)
            .ok_or(TranspileError::RowLimit(self.max_source_rows))?;
        let window = window_source_rows.min(remaining);
        let end_row = start.source_row + window;
        prepare_slab(&mut slabs.old_words, window)?;
        prepare_slab(&mut slabs.second_words, window)?;
        slabs.port_calls.clear();
        slabs.gf_pairs.clear();
        let cut = slabs
            .cut
            .get_or_insert_with(|| CutData::new(Arc::clone(&self.producer.identity)));
        cut.prepare(window)?;
        let old_words = &mut slabs.old_words;
        let second_words = &mut slabs.second_words;
        let log = &mut self.log;
        let execution = &mut self.execution;
        let finished = loop {
            let budget = end_row - log.source_row;
            let stop = log.run_window(
                &self.producer.native,
                execution,
                old_words,
                second_words,
                cut,
                &mut InlineCalls {
                    producer: self.producer,
                    port_calls: &mut slabs.port_calls,
                },
                budget,
            )?;
            match stop {
                NativeStop::Finished => break true,
                NativeStop::Budget if log.source_row == self.max_source_rows => {
                    return Err(TranspileError::RowLimit(self.max_source_rows));
                }
                NativeStop::Budget => break false,
                NativeStop::Call => {}
            }
            let rows = 1;
            if rows > self.max_source_rows - log.source_row {
                return Err(TranspileError::RowLimit(self.max_source_rows));
            }
            if rows > end_row - log.source_row {
                if log.source_row == start.source_row {
                    return Err(TranspileError::Buffer {
                        capacity: window_source_rows,
                        required: rows,
                    });
                }
                break false;
            }
            self.extensions.capture(
                execution,
                rows,
                self.producer.plan,
                cut,
                &mut slabs.gf_pairs,
            )?;
            log.source_row += rows;
        };
        let end = NativeBaseBoundary::capture(&mut execution.cpu, log.lowest, log.source_row);
        let mut packet = NativeBasePacket {
            start,
            end,
            old_words: std::mem::take(old_words),
            second_words: std::mem::take(second_words),
            port_calls: std::mem::take(&mut slabs.port_calls),
            gf_pairs: std::mem::take(&mut slabs.gf_pairs),
            reached_guest_end: finished,
            cut_data: None,
        };
        packet.check_capture(self.producer.plan.is_fixture())?;
        self.boundary = end;
        self.cursor = NativeBaseCutCursor {
            source_row: end.source_row,
            adapted_row: end.adapted_row,
            old_words: packet.old_words.len(),
            second_words: packet.second_words.len(),
        };
        packet.cut_data = slabs.cut.take();
        Ok(packet)
    }

    /// Returns the terminal guest output after the final packet.
    pub fn finish(self) -> Result<TraceOutput<()>, TranspileError> {
        Ok(self.finish_execution()?.into_output(()))
    }

    fn finish_execution(mut self) -> Result<SourceExecution, TranspileError> {
        if self.progress != Progress::Finished {
            return Err(TranspileError::TraceLog(
                "native base execution did not finish",
            ));
        }
        self.log
            .common
            .finish_ram(&mut self.execution.cpu, &mut self.execution.dimensions);
        Ok(self.execution)
    }
}

#[cfg(test)]
#[path = "../tests/base_packets/ports.rs"]
#[expect(clippy::unwrap_used, reason = "fixed fixture must trace and compile")]
mod port_tests;
