//! Bounded CPU trace log. Supply two pinned byte buffers when connecting a DMA
//! consumer. A consumer returns only after its copy has completed; successful
//! return from `timed_trace_log` is the barrier for accepting any consumed prefix.
//!
//! Version 1 counts source rows on a grid of `C`-row chunks. Version 2, the
//! expanded log of `compile_with`, counts witness rows: a straddling access
//! occupies its own row plus its `StraddleRows` count, and logs its second old
//! word after the first. Fused straddles add zero rows. Chunk `k` starts at
//! the first instruction at or past global row `k*C`, recorded in its
//! boundary, so no straddle's rows split across chunks and each start
//! overshoots its grid point by at most `MAX_OVERSHOOT`. A window ends at the
//! first instruction at or past its nominal end within the padded row count.

use super::{Context, MemoryFn, NativeState, RunTimings, TranspileError, TranspiledProgram};
use crate::source_trace::ram::AccessWidth;
use crate::source_trace::{latch_halt, DecodedInstruction, SourceExecution};
use crate::BinaryJoltProgram;
use binary_jolt_isa::{DecodeMode, SourceTraceError, SourceTraceRow};
use common::constants::{RAM_START_ADDRESS, STACK_CANARY_SIZE};
use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
use std::{
    ffi::{c_int, c_void},
    mem::size_of,
    sync::mpsc::{sync_channel, Receiver, RecvError, SyncSender, TryRecvError},
    thread::{self, Builder},
    time::Instant,
};

mod program;
pub use program::BoundTraceLog;

/// Diagnostic observation of trace log work and blocking, on the caller's host clock.
pub type TraceLogObserver<'a> = dyn Fn(&'static str, &'static str, Instant, Instant) + Sync + 'a;

fn receive<T>(
    receiver: &Receiver<T>,
    observer: Option<&TraceLogObserver<'_>>,
    name: &'static str,
) -> Result<T, RecvError> {
    let Some(observer) = observer else {
        return receiver.recv();
    };
    match receiver.try_recv() {
        Ok(value) => Ok(value),
        Err(TryRecvError::Disconnected) => Err(RecvError),
        Err(TryRecvError::Empty) => {
            let start = Instant::now();
            let result = receiver.recv();
            observer("host_wait", name, start, Instant::now());
            result
        }
    }
}

const BOUNDARY_BYTES: usize = 272;
const EXPANDED_BOUNDARY_BYTES: usize = 280;
const HEADER_BYTES: usize = 64;
const MAX_WINDOW_ROWS: usize = 1 << 24;
const MAX_CHUNKS: usize = 8192;
const TRANSPORT_LIMIT: usize = 288 << 20;
/// The most rows a chunk or window start may lie past its grid point in a
/// version 2 log: one access row plus the longest straddle body is 20 rows.
pub const MAX_OVERSHOOT: u64 = 19;

/// Checked private transport geometry. The row limit bounds execution, not truncation.
#[derive(Clone, Copy, Debug)]
pub struct TraceLogConfig {
    rows: usize,
    chunk: usize,
    chunks: usize,
    ram_words: usize,
    slot_bytes: usize,
    expanded: bool,
}

impl TraceLogConfig {
    /// Native transport domain limits, independent of bounded window storage.
    pub const MAX_LOG_BYTECODE: usize = 22;
    pub const MAX_LOG_RAM: usize = 26;
    pub const MAX_LOG_ROWS: usize = 26;

    pub fn new(padded_rows: usize, ram_words: usize) -> Result<Self, TranspileError> {
        let rows = padded_rows.min(MAX_WINDOW_ROWS);
        let mut chunk = 1024;
        while rows.div_ceil(chunk) > MAX_CHUNKS {
            chunk *= 2;
        }
        Self::with_geometry(padded_rows, ram_words, chunk, rows.div_ceil(chunk))
    }

    /// Explicit bounded geometry for qualification sweeps and short-window tests.
    pub fn with_geometry(
        rows: usize,
        ram_words: usize,
        chunk: usize,
        chunks: usize,
    ) -> Result<Self, TranspileError> {
        if !chunk.is_power_of_two() {
            return Err(TranspileError::TraceLog(
                "invalid rows, RAM extent or chunk geometry",
            ));
        }
        Self::build(rows, ram_words, chunk, chunks, false)
    }

    /// Version 2 geometry for an expanded translation. `chunk` is any row
    /// count in `1024..=8192`. Each boundary carries its row, and the values
    /// segment holds two old words per row including overshoot.
    pub fn with_expanded_geometry(
        rows: usize,
        ram_words: usize,
        chunk: usize,
        chunks: usize,
    ) -> Result<Self, TranspileError> {
        Self::build(rows, ram_words, chunk, chunks, true)
    }

    fn build(
        rows: usize,
        ram_words: usize,
        chunk: usize,
        chunks: usize,
        expanded: bool,
    ) -> Result<Self, TranspileError> {
        if !rows.is_power_of_two()
            || rows.checked_mul(8).is_none()
            || !ram_words.is_power_of_two()
            || ram_words > 1 << Self::MAX_LOG_RAM
            || rows > 1 << Self::MAX_LOG_ROWS
            || !(1024..=8192).contains(&chunk)
            || chunks == 0
            || chunks > MAX_CHUNKS
        {
            return Err(TranspileError::TraceLog(
                "invalid rows, RAM extent or chunk geometry",
            ));
        }
        let window_rows = chunk
            .checked_mul(chunks)
            .filter(|&n| n <= MAX_WINDOW_ROWS)
            .ok_or(TranspileError::TraceLog("window exceeds row cap"))?;
        let boundary_bytes = boundary_bytes(expanded);
        let row_bound = window_rows + if expanded { MAX_OVERSHOOT as usize } else { 0 };
        let value_words = row_bound * Self::log_words_per_row(expanded) + 1;
        let slot_bytes = (chunks + 1)
            .checked_mul(boundary_bytes)
            .and_then(|n| n.checked_add(HEADER_BYTES))
            .and_then(|n| value_words.checked_mul(8).and_then(|m| n.checked_add(m)))
            .ok_or(TranspileError::TraceLog("slot capacity overflow"))?;
        // The remaining ceiling covers the two bounded channels, descriptors and
        // the producer thread's 2 MiB stack, independently of the execution length.
        if slot_bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(3 << 20))
            .is_none_or(|n| n > TRANSPORT_LIMIT)
        {
            return Err(TranspileError::TraceLog("transport exceeds 288 MiB"));
        }
        Ok(Self {
            rows,
            chunk,
            chunks,
            ram_words,
            slot_bytes,
            expanded,
        })
    }
    pub fn padded_rows(self) -> usize {
        self.rows
    }
    pub fn slot_bytes(self) -> usize {
        self.slot_bytes
    }
    pub fn chunk_rows(self) -> usize {
        self.chunk
    }
    pub fn window_chunks(self) -> usize {
        self.chunks
    }
    pub fn transport_capacity(self) -> usize {
        self.slot_bytes * 2 + (3 << 20)
    }
    /// Whether rows are expanded witness rows (version 2).
    pub fn is_expanded(self) -> bool {
        self.expanded
    }
    /// Maximum old words recorded per witness row in this transport version.
    pub const fn log_words_per_row(expanded: bool) -> usize {
        if expanded {
            2
        } else {
            1
        }
    }
    fn boundary_bytes(self) -> usize {
        boundary_bytes(self.expanded)
    }
    fn log_start(self) -> usize {
        HEADER_BYTES + (self.chunks + 1) * self.boundary_bytes()
    }
}

fn boundary_bytes(expanded: bool) -> usize {
    if expanded {
        EXPANDED_BOUNDARY_BYTES
    } else {
        BOUNDARY_BYTES
    }
}

/// x0 is implicit; the encoding is independent of Rust layout. Version 2
/// appends `row`, the absolute expanded row of the boundary's instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterBoundary {
    pub registers: [u64; 31],
    pub pc: u64,
    pub ram_zero: u64,
    pub memory_count: u64,
    pub row: Option<u64>,
}

fn word(bytes: &[u8], index: usize) -> u64 {
    let mut value = [0; 8];
    value.copy_from_slice(&bytes[index * 8..(index + 1) * 8]);
    u64::from_le_bytes(value)
}

impl RegisterBoundary {
    /// The length selects the version: 272 bytes, or 280 with `row`.
    pub fn decode(bytes: &[u8]) -> Result<Self, TranspileError> {
        let row = match bytes.len() {
            BOUNDARY_BYTES => None,
            EXPANDED_BOUNDARY_BYTES => Some(word(bytes, 34)),
            _ => return Err(TranspileError::TraceLog("boundary length")),
        };
        Ok(Self {
            registers: std::array::from_fn(|i| word(bytes, i)),
            pc: word(bytes, 31),
            ram_zero: word(bytes, 32),
            memory_count: word(bytes, 33),
            row,
        })
    }
    pub fn encode(&self) -> Vec<u8> {
        self.registers
            .iter()
            .copied()
            .chain([self.pc, self.ram_zero, self.memory_count])
            .chain(self.row)
            .flat_map(u64::to_le_bytes)
            .collect()
    }
}

/// In version 2, `first_row` is boundary 0's row, `first_chunk` its grid
/// chunk `first_row / chunk_rows`, `chunks` the lanes, and `rows` the
/// expanded rows up to the final boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowHeader {
    pub expanded: bool,
    pub first_row: u64,
    pub rows: u64,
    pub chunk_rows: u64,
    pub first_chunk: u64,
    pub chunks: u64,
    pub log_base: u64,
    pub log_count: u64,
}

impl WindowHeader {
    pub fn encode(self) -> [u8; HEADER_BYTES] {
        let mut bytes = [0; HEADER_BYTES];
        for (slot, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip([
            if self.expanded { 2 } else { 1 },
            self.first_row,
            self.rows,
            self.chunk_rows,
            self.first_chunk,
            self.chunks,
            self.log_base,
            self.log_count,
        ]) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, TranspileError> {
        if bytes.len() != HEADER_BYTES || !matches!(word(bytes, 0), 1 | 2) {
            return Err(TranspileError::TraceLog("header length or version"));
        }
        let expanded = word(bytes, 0) == 2;
        let header = Self {
            expanded,
            first_row: word(bytes, 1),
            rows: word(bytes, 2),
            chunk_rows: word(bytes, 3),
            first_chunk: word(bytes, 4),
            chunks: word(bytes, 5),
            log_base: word(bytes, 6),
            log_count: word(bytes, 7),
        };
        if expanded {
            return header.check_expanded();
        }
        if !header.chunk_rows.is_power_of_two()
            || header.chunk_rows < 1024
            || header.chunk_rows > MAX_WINDOW_ROWS as u64
            || header.rows == 0
            || header.rows > MAX_WINDOW_ROWS as u64
            || header.chunks == 0
            || header.chunks > MAX_CHUNKS as u64
            || header.chunks != header.rows.div_ceil(header.chunk_rows)
            || header.log_count > header.rows
            || header.log_base > header.first_row
            || header.first_row
                != header
                    .first_chunk
                    .checked_mul(header.chunk_rows)
                    .ok_or(TranspileError::TraceLog("row offset overflow"))?
            || header.first_row.checked_add(header.rows).is_none()
            || header.log_base.checked_add(header.log_count).is_none()
        {
            return Err(TranspileError::TraceLog("inconsistent window geometry"));
        }
        Ok(header)
    }

    fn check_expanded(self) -> Result<Self, TranspileError> {
        let chunk = self.chunk_rows;
        let start = self
            .first_chunk
            .checked_mul(chunk)
            .ok_or(TranspileError::TraceLog("row offset overflow"))?;
        // The last lane starts at most MAX_OVERSHOOT past its grid point and
        // ends at most MAX_OVERSHOOT past the window's nominal end.
        let lanes_start = (self.chunks.saturating_sub(1))
            .checked_mul(chunk)
            .and_then(|n| n.checked_add(start));
        let nominal_end = self
            .chunks
            .checked_mul(chunk)
            .and_then(|n| n.checked_add(start))
            .and_then(|n| n.checked_add(MAX_OVERSHOOT));
        let end = self.first_row.checked_add(self.rows);
        let words = TraceLogConfig::log_words_per_row(self.expanded) as u64;
        if !(1024..=8192).contains(&chunk)
            || self.rows == 0
            || self.chunks == 0
            || self.chunks > MAX_CHUNKS as u64
            || self.chunks * chunk > MAX_WINDOW_ROWS as u64
            || self.first_row < start
            || self.first_row - start > MAX_OVERSHOOT
            || self.log_count.div_ceil(words) > self.rows
            || self.log_base.div_ceil(words) > self.first_row
            || self.log_base.checked_add(self.log_count).is_none()
            || end.is_none()
            || lanes_start.is_none_or(|n| end <= Some(n))
            || nominal_end.is_none_or(|n| end > Some(n))
        {
            return Err(TranspileError::TraceLog("inconsistent window geometry"));
        }
        Ok(self)
    }
}

/// Three transport segments, concatenated in this order on the device. The
/// extra zero word in `values` is storage lookahead and is excluded from log_count.
/// Borrowing prevents the slot from returning to the producer during a copy.
pub struct TraceLogWindow<'a> {
    pub header: WindowHeader,
    header_bytes: &'a [u8],
    boundaries: &'a [u8],
    values: &'a [u8],
}

impl<'a> TraceLogWindow<'a> {
    pub fn decode(
        header: &'a [u8],
        boundaries: &'a [u8],
        values: &'a [u8],
    ) -> Result<Self, TranspileError> {
        let decoded = WindowHeader::decode(header)?;
        let width = boundary_bytes(decoded.expanded);
        let boundary_len = usize::try_from(decoded.chunks + 1)
            .ok()
            .and_then(|n| n.checked_mul(width));
        let value_len = usize::try_from(decoded.log_count + 1)
            .ok()
            .and_then(|n| n.checked_mul(8));
        if boundary_len != Some(boundaries.len())
            || value_len != Some(values.len())
            || word(values, values.len() / 8 - 1) != 0
        {
            return Err(TranspileError::TraceLog(
                "window payload length or lookahead",
            ));
        }
        let mut previous = decoded.log_base;
        let mut prior_row = 0;
        let words = TraceLogConfig::log_words_per_row(decoded.expanded) as u64;
        for (index, bytes) in boundaries.chunks_exact(width).enumerate() {
            let boundary = RegisterBoundary::decode(bytes)?;
            let row = match boundary.row {
                None => (index as u64)
                    .saturating_mul(decoded.chunk_rows)
                    .min(decoded.rows),
                Some(row) => {
                    let row = row
                        .checked_sub(decoded.first_row)
                        .ok_or(TranspileError::TraceLog("boundary rows"))?;
                    // Header checks bound the grid arithmetic and the final row.
                    let grid = (decoded.first_chunk + index as u64) * decoded.chunk_rows;
                    let last = index as u64 == decoded.chunks;
                    if (index == 0 && row != 0)
                        || (index > 0 && row <= prior_row)
                        || (last && row != decoded.rows)
                        || (!last
                            && (decoded.first_row + row < grid
                                || decoded.first_row + row - grid > MAX_OVERSHOOT))
                    {
                        return Err(TranspileError::TraceLog("boundary rows"));
                    }
                    row
                }
            };
            if boundary.row.is_none() {
                prior_row = (index.saturating_sub(1) as u64)
                    .saturating_mul(decoded.chunk_rows)
                    .min(decoded.rows);
            }
            if boundary.memory_count < previous
                || (boundary.memory_count - previous).div_ceil(words) > row - prior_row
                || (index == 0 && boundary.memory_count != decoded.log_base)
            {
                return Err(TranspileError::TraceLog("boundary log offsets"));
            }
            previous = boundary.memory_count;
            if boundary.row.is_some() {
                prior_row = row;
            }
        }
        if previous != decoded.log_base + decoded.log_count {
            return Err(TranspileError::TraceLog("terminal log offset"));
        }
        Ok(Self {
            header: decoded,
            header_bytes: header,
            boundaries,
            values,
        })
    }
    pub fn segments(&self) -> [&'a [u8]; 3] {
        [self.header_bytes, self.boundaries, self.values]
    }
    pub fn boundary(&self, index: usize) -> Option<RegisterBoundary> {
        self.boundaries
            .chunks_exact(boundary_bytes(self.header.expanded))
            .nth(index)
            .and_then(|b| RegisterBoundary::decode(b).ok())
    }
    pub fn old_words(&self) -> impl Iterator<Item = u64> + '_ {
        self.values[..self.values.len() - 8]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| word(bytes, 0))
    }
    pub fn payload_bytes(&self) -> usize {
        self.header_bytes.len() + self.boundaries.len() + self.values.len()
    }
}

#[derive(Debug)]
pub struct TraceLogSummary {
    pub windows: usize,
    pub memory_instructions: u64,
    pub value_bytes: u64,
    pub transport_bytes: usize,
    pub transport_capacity: usize,
    pub cpu_ram_capacity: usize,
    pub program_capacity: usize,
    pub io_capacity: usize,
    pub final_ram: Vec<u64>,
    pub final_pc: u64,
    /// Rows logged: source rows in version 1, expanded rows in version 2.
    pub rows: u64,
}

#[repr(C)]
pub(super) struct FastRam {
    ram: *mut u64,
    fast_end: u64,
    canary_start: u64,
    canary_end: u64,
    lowest: u64,
    ram_zero: u64,
    log_base: u64,
    min_address: u64,
    max_address: u64,
}

/// The expanded translation's RAM block: the window's first row in, the
/// rows its straddles added and the boundaries it captured out.
#[repr(C)]
struct ExpandedRam {
    fast: FastRam,
    row_base: u64,
    added: u64,
    captures: u64,
}

pub(super) type TraceLogFn = unsafe extern "C" fn(
    *mut NativeState,
    u64,
    *mut SourceTraceRow,
    *mut c_void,
    MemoryFn,
    *mut FastRam,
    *mut u8,
    *mut u8,
    u64,
) -> c_int;

struct FilledSlot<'a> {
    bytes: &'a mut [u8],
    header: WindowHeader,
}

impl TranspiledProgram {
    /// Runs the checked producer concurrently with an ordered consumer. Supply
    /// two exactly sized slots; DMA callers must pin them before this call and
    /// wait for copy completion before returning from `consume`. Any failure
    /// rejects the whole attempt, including already consumed windows.
    pub fn timed_trace_log(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        config: TraceLogConfig,
        slots: [&mut [u8]; 2],
        consume: impl FnMut(TraceLogWindow<'_>) -> Result<(), TranspileError>,
    ) -> Result<(TraceOutput<TraceLogSummary>, RunTimings), TranspileError> {
        self.check_program_identity(program)?;
        self.timed_trace_log_inner(program, inputs, config, slots, consume, None)
    }

    fn timed_trace_log_inner(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        config: TraceLogConfig,
        slots: [&mut [u8]; 2],
        mut consume: impl FnMut(TraceLogWindow<'_>) -> Result<(), TranspileError>,
        observer: Option<&TraceLogObserver<'_>>,
    ) -> Result<(TraceOutput<TraceLogSummary>, RunTimings), TranspileError> {
        if self.library.trace_log.is_none() {
            return Err(TranspileError::TraceLog("execution-only translation"));
        }
        if self.program.instructions.len() > 1 << TraceLogConfig::MAX_LOG_BYTECODE {
            return Err(TranspileError::TraceLog("bytecode exceeds native capacity"));
        }
        if self.mode != DecodeMode::Strict {
            return Err(TranspileError::TraceLog(
                "DeviceTrace requires strict decoding",
            ));
        }
        if slots.iter().any(|slot| slot.len() != config.slot_bytes) {
            return Err(TranspileError::TraceLog(
                "expected exactly two bounded slots",
            ));
        }
        let started = Instant::now();
        if let Some(observer) = observer {
            observer("trace_log", "start", started, started);
        }
        thread::scope(|scope| {
            let (free_tx, free_rx) = sync_channel(2);
            let (ready_tx, ready_rx) = sync_channel(2);
            for slot in slots {
                free_tx.send(slot).map_err(|_| TranspileError::Consumer)?;
            }
            let producer = Builder::new()
                .name("jolt-trace_log".into())
                .stack_size(2 << 20)
                .spawn_scoped(scope, move || {
                    let setup_start = observer.map(|_| Instant::now());
                    let execution = self.initialize_bound(program, inputs)?;
                    if let (Some(observer), Some(start)) = (observer, setup_start) {
                        observer("trace_log", "initialize", start, Instant::now());
                    }
                    let execution_start = observer.map(|_| Instant::now());
                    let result =
                        self.produce(execution, config, free_rx, ready_tx, started, observer);
                    if let (Some(observer), Some(start)) = (observer, execution_start) {
                        let end = Instant::now();
                        observer("trace_log", "execute_and_finalize", start, end);
                        observer("trace_log", "finished", end, end);
                    }
                    result
                })?;
            let mut consumer_error = None;
            while let Ok(FilledSlot { bytes, header }) =
                receive(&ready_rx, observer, "trace_log_ready_slot_blocked")
            {
                let boundary_end =
                    HEADER_BYTES + (header.chunks as usize + 1) * config.boundary_bytes();
                let value_end = config.log_start() + (header.log_count as usize + 1) * 8;
                // The producer lends the same slot the native executor filled.
                // Only externally supplied segments go through the wire decoder.
                let window = TraceLogWindow {
                    header,
                    header_bytes: &bytes[..HEADER_BYTES],
                    boundaries: &bytes[HEADER_BYTES..boundary_end],
                    values: &bytes[config.log_start()..value_end],
                };
                if let Err(error) = consume(window) {
                    consumer_error = Some(error);
                    break;
                }
                let _ = free_tx.send(bytes);
            }
            drop(ready_rx);
            drop(free_tx);
            let join_start = observer.map(|_| Instant::now());
            let result = producer.join().map_err(|_| TranspileError::Producer)?;
            if let (Some(observer), Some(start)) = (observer, join_start) {
                observer(
                    "host_wait",
                    "trace_log_producer_join",
                    start,
                    Instant::now(),
                );
            }
            if let Some(error) = consumer_error {
                return Err(error);
            }
            result
        })
    }

    fn produce<'a>(
        &self,
        mut execution: SourceExecution,
        config: TraceLogConfig,
        free: Receiver<&'a mut [u8]>,
        ready: SyncSender<FilledSlot<'a>>,
        run_started: Instant,
        observer: Option<&TraceLogObserver<'_>>,
    ) -> Result<(TraceOutput<TraceLogSummary>, RunTimings), TranspileError> {
        let trace_log = self
            .library
            .trace_log
            .ok_or(TranspileError::TraceLog("execution-only translation"))?;
        if config.expanded != self.straddles.is_some() {
            return Err(TranspileError::TraceLog(
                "version 2 geometry requires the expanded translation",
            ));
        }
        let cpu = &mut execution.cpu;
        let layout = cpu.ram.jolt_device.memory_layout.clone();
        let lowest = layout.get_lowest_address();
        let ram_end = lowest
            .checked_add((config.ram_words * 8) as u64)
            .ok_or(TranspileError::TraceLog("RAM extent overflow"))?;
        for &(address, byte) in &self.memory_init {
            if byte != 0 && (address < lowest || address >= ram_end) {
                return Err(TranspileError::TraceLog(
                    "initial image exceeds canonical RAM",
                ));
            }
        }
        let ram_zero = cpu
            .ram
            .load_observed(lowest, AccessWidth::Doubleword)
            .1
            .value;
        let (ram, ram_len) = cpu.ram.data.native_flat_parts();
        let fast = FastRam {
            ram,
            fast_end: layout.heap_end.min(
                RAM_START_ADDRESS
                    .checked_add((ram_len * 8) as u64)
                    .ok_or(TranspileError::TraceLog("RAM allocation overflow"))?,
            ),
            // Both bounds are whole doublewords, so the native aligned-access
            // guard, which tests the first byte of the store, sends every store
            // to a doubleword that overlaps the canary to the checked callback.
            canary_start: layout.stack_end & !7,
            canary_end: layout
                .stack_end
                .checked_add(STACK_CANARY_SIZE)
                .and_then(|end| end.checked_next_multiple_of(8))
                .ok_or(TranspileError::TraceLog("canary overflow"))?,
            lowest,
            ram_zero,
            log_base: 0,
            min_address: u64::MAX,
            max_address: 0,
        };
        let fast = if config.expanded {
            FastRam {
                fast_end: fast.fast_end & !7,
                ..fast
            }
        } else {
            fast
        };
        let mut ram = ExpandedRam {
            fast,
            row_base: 0,
            added: 0,
            captures: 0,
        };
        let mut windows = 0;
        let mut transport_bytes = 0;
        // The absolute row of the next window; source rows in version 1.
        let mut row = 0_u64;
        let (chunk, rows) = (config.chunk as u64, config.rows as u64);
        let width = config.boundary_bytes();
        let words_per_row = TraceLogConfig::log_words_per_row(config.expanded) as u64;
        let setup = run_started.elapsed();
        let started = Instant::now();
        loop {
            let bytes = receive(&free, observer, "trace_log_free_slot_blocked")
                .map_err(|_| TranspileError::Consumer)?;
            // Every window starts at or just past a grid point; it runs to the
            // first instruction start at or past its nominal end.
            let first_chunk = row / chunk;
            let nominal_end = ((first_chunk + config.chunks as u64) * chunk).min(rows);
            let budget = nominal_end
                .checked_sub(row)
                .filter(|&budget| budget > 0)
                .ok_or(TranspileError::RowLimit(config.rows))?;
            ram.row_base = row;
            ram.added = 0;
            let cpu = &mut execution.cpu;
            let mut state = NativeState {
                x: std::array::from_fn(|i| cpu.x[i] as u64),
                pc: cpu.read_pc(),
                count: 0,
            };
            let mut context = Context {
                program: &self.program,
                cpu,
                dimensions: &mut execution.dimensions,
                error: None,
            };
            // SAFETY: native_flat_parts loans this CPU's allocation without cloning.
            // Generated guards admit a direct access only when its backing words,
            // two for a straddle, are allocated and aligned in observable RAM, and,
            // for a write, when the byte range excludes protected code words and the canary.
            // The u64 read-modify-write may span protected bytes; it preserves them.
            // No pointer access overlaps a Rust callback. Slots cover all old words,
            // including overshoot and the second word of each straddle, plus the
            // boundaries and padding. Each instruction checks budget before writing.
            let status = unsafe {
                trace_log(
                    &raw mut state,
                    budget,
                    std::ptr::null_mut(),
                    (&raw mut context).cast(),
                    self.library.memory,
                    // The expanded translation reads the whole block.
                    (&raw mut ram).cast::<FastRam>(),
                    bytes.as_mut_ptr().add(config.log_start()),
                    bytes.as_mut_ptr().add(HEADER_BYTES),
                    config.chunk as u64,
                )
            };
            if let Some(error) = context.error {
                return Err(error);
            }
            for (dest, value) in context.cpu.x.iter_mut().zip(state.x) {
                *dest = value as i64;
            }
            context.cpu.update_pc(state.pc);
            let added = if config.expanded { ram.added } else { 0 };
            let source_rows = state
                .count
                .checked_sub(added)
                .ok_or(TranspileError::TraceLog("native row underflow"))?;
            context.cpu.trace_len += source_rows as usize;
            context.dimensions.trace_length += source_rows as usize;
            match status {
                0 | 1 => {}
                2 => return Err(SourceTraceError::PcOutsideProgram { pc: state.pc }.into()),
                6 => return Err(SourceTraceError::EndedWithoutHalt { pc: state.pc }.into()),
                _ => {
                    let instruction = self
                        .program
                        .instructions
                        .iter()
                        .find(|i| i.instruction.address() == state.pc)
                        .ok_or(TranspileError::TraceLog("native fault PC"))?;
                    return Err(SourceTraceError::UnsupportedInstruction {
                        pc: state.pc,
                        kind: instruction.kind,
                    }
                    .into());
                }
            }
            // Rows past the statement's limit are refused before any window
            // that holds them is published, whatever the transport slack.
            let end_row = row + state.count;
            if end_row > rows || (status == 1 && end_row == rows) {
                return Err(TranspileError::RowLimit(config.rows));
            }
            if status == 0 {
                let terminal = self
                    .program
                    .instructions
                    .iter()
                    .find(|i| i.instruction.address() == state.pc)
                    .ok_or(TranspileError::TraceLog("terminal PC"))?;
                if !latch_halt(&mut execution.cpu, terminal.kind) {
                    return Err(TranspileError::TraceLog("terminal must be a halt"));
                }
                // A later window never starts at a halt, since the dispatch at
                // the budget runs one; only a halt at the entry PC ends a run
                // with no rows, and that run publishes no window.
                if state.count == 0 {
                    break;
                }
            }
            let fast = &mut ram.fast;
            if fast.min_address != u64::MAX {
                if fast.min_address < lowest || fast.max_address >= ram_end {
                    return Err(TranspileError::TraceLog("access exceeds canonical RAM"));
                }
                execution.dimensions.ram_bounds.observe(fast.min_address);
                execution.dimensions.ram_bounds.observe(fast.max_address);
            }
            // Version 2 lanes are the boundaries the native code captured
            // before its final one; overshoot leaves the grid count unreliable.
            let chunks = if config.expanded {
                ram.captures
                    .checked_sub(1)
                    .filter(|&lanes| lanes > 0 && lanes <= config.chunks as u64)
                    .ok_or(TranspileError::TraceLog("native capture count"))?
                    as usize
            } else {
                (state.count as usize).div_ceil(config.chunk)
            };
            let end = RegisterBoundary::decode(
                &bytes[HEADER_BYTES + chunks * width..HEADER_BYTES + (chunks + 1) * width],
            )?;
            let log_count = end
                .memory_count
                .checked_sub(fast.log_base)
                .filter(|&count| count.div_ceil(words_per_row) <= state.count)
                .ok_or(TranspileError::TraceLog("native log count exceeds window"))?;
            let header = WindowHeader {
                expanded: config.expanded,
                first_row: row,
                rows: state.count,
                chunk_rows: chunk,
                first_chunk,
                chunks: chunks as u64,
                log_base: fast.log_base,
                log_count,
            };
            bytes[..HEADER_BYTES].copy_from_slice(&header.encode());
            let lookahead = config.log_start() + log_count as usize * 8;
            bytes[lookahead..lookahead + 8].fill(0);
            fast.log_base = end.memory_count;
            row = end_row;
            windows += 1;
            transport_bytes += HEADER_BYTES + (chunks + 1) * width + (log_count as usize + 1) * 8;
            ready
                .send(FilledSlot { bytes, header })
                .map_err(|_| TranspileError::Consumer)?;
            if status == 0 {
                break;
            }
        }
        drop(ready);
        let execute = started.elapsed();
        let started = Instant::now();
        let mut final_ram = Vec::new();
        final_ram
            .try_reserve_exact(config.ram_words)
            .map_err(|e| TranspileError::Allocation(e.to_string()))?;
        let cpu = &mut execution.cpu;
        let io_words = config
            .ram_words
            .min(((RAM_START_ADDRESS - lowest) / 8) as usize);
        for index in 0..io_words {
            let address = lowest + index as u64 * 8;
            final_ram.push(
                cpu.ram
                    .load_observed(address, AccessWidth::Doubleword)
                    .1
                    .value,
            );
        }
        let (words, _) = cpu.ram.data.flat_parts();
        let count = (config.ram_words - io_words).min(words.len());
        final_ram.extend_from_slice(&words[..count]);
        final_ram.resize(config.ram_words, 0);
        let device = &cpu.ram.jolt_device;
        let io_capacity = [
            &device.inputs,
            &device.outputs,
            &device.trusted_advice,
            &device.untrusted_advice,
        ]
        .into_iter()
        .map(|v| v.capacity())
        .sum();
        let mut summary = TraceLogSummary {
            windows,
            memory_instructions: ram.fast.log_base,
            value_bytes: ram.fast.log_base * 8,
            transport_bytes,
            transport_capacity: config.transport_capacity(),
            cpu_ram_capacity: ram_len * 8,
            program_capacity: self.elf.capacity()
                + self.memory_init.capacity() * size_of::<(u64, u8)>()
                + self.program.instructions.capacity() * size_of::<DecodedInstruction>()
                + self.program.table.capacity_bytes(),
            io_capacity,
            final_ram,
            final_pc: cpu.read_pc(),
            rows: row,
        };
        let (advice, memory, _, device) = execution.cpu.finish();
        drop(memory);
        let advice = advice.into_bytes();
        summary.io_capacity += advice.capacity();
        let output =
            TraceOutput::with_dimensions(execution.dimensions, summary, device, None, Some(advice));
        Ok((
            output,
            RunTimings {
                setup,
                execute,
                finalize: started.elapsed(),
            },
        ))
    }
}

const _: () = assert!(size_of::<FastRam>() == 72);
const _: () = assert!(size_of::<ExpandedRam>() == 96);
