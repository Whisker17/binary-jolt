use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{GfPairWords, PortCycle, SecondWord, INSTRUCTION_BYTES};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_riscv::{RamRead, RegisterRead, RegisterState, RegisterWrite};
use rayon::prelude::*;

use super::*;
use crate::source_trace::ram::RamWords;
use crate::source_trace::{CallRecords, KeccakTrace, MemoryAccess};
use tracer::emulator::{
    cpu::Cpu,
    io_gap::{final_memory_image, IoGapMemory},
    terminal::DummyTerminal,
};

pub(super) mod cache;
mod sharded;
use cache::prepare_node;
pub use cache::{
    compile_node_binary, preload_node_binary, preload_node_binary_with_memory, NativeNodeBinary,
    NativeNodePreload,
};
use sharded::ShardedNodeKernel;

const NO_TRANSLATION: CompileTimings = CompileTimings {
    generate: Duration::ZERO,
    compile: Duration::ZERO,
    load: Duration::ZERO,
};

/// Target source rows per compact lane. Indivisible extensions may cross it.
pub const NATIVE_NODE_LANE_ROWS: usize = 512;

/// Exact inputs the node guest will see, including any count footer in advice.
/// The caller provides the same bytecode and store protections used by the prover.
pub struct NativeNodeRequest<'a> {
    pub inputs: TraceInputs,
    pub bytecode: &'a Bytecode,
    pub decode: DecodeMode,
    pub protected_words: Option<ProtectedWords>,
    pub max_source_rows: usize,
}

enum NodeKernel {
    Preloaded {
        native: Arc<TranspiledProgram>,
        allow_misaligned: bool,
    },
    Sharded(Arc<ShardedNodeKernel>),
}

/// An authenticated node translation bound to the program it executes.
pub struct NativeNodeProgram {
    program: Arc<BinaryJoltProgram>,
    kernel: NodeKernel,
}

struct NodeCapture {
    inputs: TraceInputs,
    protected_words: Option<ProtectedWords>,
    max_source_rows: usize,
    allow_misaligned: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeCaptureMode {
    Count,
    Replay,
    Compact,
}

impl From<NativeNodeRequest<'_>> for NodeCapture {
    fn from(request: NativeNodeRequest<'_>) -> Self {
        Self {
            inputs: request.inputs,
            protected_words: request.protected_words,
            max_source_rows: request.max_source_rows,
            allow_misaligned: request.bytecode.configuration().zicclsm(),
        }
    }
}

/// One native node execution. RAM accesses emit their old aligned words.
pub struct NativeNodeTrace {
    program: Arc<SourceProgram>,
    checkpoints: Vec<NativeNodeCheckpoint>,
    words: Vec<u64>,
    second_words: Vec<SecondWord>,
    ports: Vec<PortCycle>,
    gf_pairs: Vec<GfPairWords>,
    records: Option<ExecutionRecords>,
    compact: Option<CompactNodeTrace>,
    rows: usize,
    /// M population of the supplied request, including any guest padding.
    pub m_counts: [u64; MOpcode::ALL.len()],
    /// The counting pass used to fill a fresh request's advice footer.
    pub calibration: Option<NativeNodeCalibration>,
    pub final_pc: u64,
    /// Translation cost for this request. Generate, compile and load are zero on a hit.
    pub translation: CompileTimings,
    pub cache_lookup: Duration,
    pub execution: RunTimings,
}

struct CompactNodeTrace {
    ram_zero: u64,
    final_memory: Option<NativeNodeFinalMemory>,
}

struct NativeNodeFinalMemory {
    memory: RamWords,
    io_gap: IoGapMemory,
}

/// A lane of compact device input. The two row ordinals coincide for nodes.
pub struct NativeNodeLane<'a> {
    pub start: NativeBaseBoundary,
    pub end: NativeBaseBoundary,
    pub old_words: &'a [u64],
    pub reached_guest_end: bool,
}

pub struct NativeNodeCalibration {
    pub natural_m_counts: [u64; MOpcode::ALL.len()],
    pub timings: RunTimings,
}

/// Start or end of an independently expandable span. Register 32 holds the GF128 scratch word.
#[derive(Clone, Copy)]
pub struct NativeNodeCheckpoint {
    pub row: usize,
    pub pc: u64,
    pub registers: [u64; 33],
    pub word: usize,
}

impl NativeNodeCheckpoint {
    fn capture(cpu: &Cpu, row: usize, word: usize) -> Self {
        Self {
            row,
            pc: cpu.read_pc(),
            registers: std::array::from_fn(|r| cpu.x[r] as u64),
            word,
        }
    }

    fn boundary(&self, ram_zero: u64) -> NativeBaseBoundary {
        NativeBaseBoundary {
            source_row: self.row,
            adapted_row: self.row,
            pc: self.pc,
            registers: std::array::from_fn(|index| self.registers[index]),
            ram_zero,
        }
    }
}

#[repr(C)]
pub(super) struct NodeLog {
    pub(super) next: *mut u64,
    pub(super) m_counts: [u64; MOpcode::ALL.len()],
    pub(super) ram: *mut u64,
    ram_end: u64,
    store_floor: u64,
    min_address: u64,
    max_address: u64,
}

const _: () = assert!(size_of::<NodeLog>() == (MOpcode::ALL.len() + 6) * 8);

impl NodeLog {
    pub(super) fn new(
        cpu: &mut SourceCpu,
        table: &InstructionTable,
    ) -> Result<Self, TranspileError> {
        let store_floor = cpu
            .ram
            .store_floor(table.code_end())
            .ok_or(TranspileError::TraceLog("missing native node store bounds"))?;
        let heap_end = cpu.ram.jolt_device.memory_layout.heap_end;
        let ram_bytes = cpu.ram.data.access_bytes();
        let ram_end = RAM_START_ADDRESS
            .checked_add(ram_bytes)
            .ok_or(TranspileError::TraceLog("native node RAM end overflow"))?;
        Ok(Self {
            next: std::ptr::null_mut(),
            m_counts: [0; MOpcode::ALL.len()],
            ram: std::ptr::null_mut(),
            ram_end: ram_end.min(heap_end) & !7,
            store_floor,
            min_address: u64::MAX,
            max_address: 0,
        })
    }

    pub(super) fn loan_ram(&mut self, cpu: &mut SourceCpu) {
        self.ram = cpu.ram.data.native_flat_parts_tracked().0;
    }

    pub(super) fn finish_ram(&self, cpu: &mut SourceCpu, dimensions: &mut ExecutionDimensions) {
        if self.max_address >= RAM_START_ADDRESS {
            cpu.ram.data.observe_native_access(self.max_address);
        }
        if self.max_address != 0 {
            dimensions.ram_bounds.observe(self.min_address);
            dimensions.ram_bounds.observe(self.max_address);
        }
    }
}

#[repr(C)]
struct NativeNodeMemory {
    memory: NativeMemory,
    ram: *mut u64,
}

const _: () = assert!(size_of::<NativeNodeMemory>() == 40);

pub(super) unsafe extern "C" fn memory_node(
    context: *mut c_void,
    index: u32,
    base: u64,
    value: u64,
    output: *mut NativeMemory,
) -> c_int {
    // SAFETY: the node entry passes its live context.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    // SAFETY: the node entry passes its local 40-byte Mem, which matches NativeNodeMemory.
    let output = unsafe { &mut *output.cast::<NativeNodeMemory>() };
    // Bounce Zicclsm straddles to the checked Rust step before mutating RAM so
    // capture_node records the second word at the exact source row.
    if context.cpu.ram.source_misaligned_accesses {
        if let Some(instruction) = context.program.instructions.get(index as usize) {
            if let Some(access) = instruction.access() {
                let width = match access {
                    MemoryAccess::Load { width, .. } | MemoryAccess::Store { width } => width,
                };
                let ea = base.wrapping_add(instruction.operands.imm as u64);
                if (ea & 7) + u64::from(width.bytes()) > 8 {
                    return 1;
                }
            }
        }
    }
    context.callback(|context| {
        let _ = context.access(index, base, value, &mut output.memory)?;
        output.ram = context.cpu.ram.data.native_flat_parts_tracked().0;
        Ok(())
    })
}

/// Executes an RV64IM node image with optional Xgf128 and Xkeccak. The
/// translation is cached by image and lowering plan on the current host.
/// A padded request must already carry its canonical advice footer.
pub fn execute_node(
    program: &BinaryJoltProgram,
    request: NativeNodeRequest<'_>,
) -> Result<TraceOutput<NativeNodeTrace>, TranspileError> {
    let (native, translation, cache_lookup) = prepare_node(program, &request)?;
    native.capture_node(
        program,
        request.into(),
        translation,
        cache_lookup,
        NodeCaptureMode::Replay,
    )
}

impl NativeNodeProgram {
    fn preloaded(&self) -> Result<(&TranspiledProgram, bool), TranspileError> {
        match &self.kernel {
            NodeKernel::Preloaded {
                native,
                allow_misaligned,
            } => Ok((native, *allow_misaligned)),
            NodeKernel::Sharded(_) => Err(TranspileError::TraceLog(
                "sharded native node program requires execute_keccak_replay",
            )),
        }
    }

    /// Captures a request for the preloaded program. A padded request must
    /// already carry its canonical advice footer.
    pub fn execute(
        &self,
        inputs: TraceInputs,
        protected_words: Option<ProtectedWords>,
        max_source_rows: usize,
    ) -> Result<TraceOutput<NativeNodeTrace>, TranspileError> {
        let (native, allow_misaligned) = self.preloaded()?;
        native.capture_node(
            &self.program,
            NodeCapture {
                inputs,
                protected_words,
                max_source_rows,
                allow_misaligned,
            },
            NO_TRANSLATION,
            Duration::ZERO,
            NodeCaptureMode::Replay,
        )
    }

    /// Captures a replay trace and expands it in parallel into a `KeccakTrace`,
    /// returning `(output, m_counts, final_pc)`.
    pub fn execute_keccak_replay(
        &self,
        bytecode: &Bytecode,
        inputs: TraceInputs,
        protected_words: Option<ProtectedWords>,
        max_source_rows: usize,
        capture_witness: bool,
    ) -> Result<(TraceOutput<KeccakTrace>, [u64; MOpcode::ALL.len()], u64), TranspileError> {
        match &self.kernel {
            NodeKernel::Sharded(kernel) => kernel.execute_keccak_replay(
                &self.program,
                bytecode,
                inputs,
                protected_words,
                max_source_rows,
                capture_witness,
            ),
            NodeKernel::Preloaded { .. } => {
                let output = self.execute(inputs, protected_words, max_source_rows)?;
                let m_counts = output.trace.m_counts;
                let final_pc = output.trace.final_pc;
                let trace = if capture_witness {
                    output.trace.into_keccak()?
                } else {
                    KeccakTrace {
                        ports: output.trace.ports,
                        ..KeccakTrace::default()
                    }
                };
                Ok((
                    TraceOutput::with_dimensions(
                        output.dimensions,
                        trace,
                        output.device,
                        None,
                        output.advice_tape,
                    ),
                    m_counts,
                    final_pc,
                ))
            }
        }
    }

    /// Captures device lanes and final RAM for a node with a read-only RAM word zero.
    pub fn execute_compact(
        &self,
        inputs: TraceInputs,
        protected_words: Option<ProtectedWords>,
        max_source_rows: usize,
    ) -> Result<TraceOutput<NativeNodeTrace>, TranspileError> {
        let (native, allow_misaligned) = self.preloaded()?;
        native.capture_node(
            &self.program,
            NodeCapture {
                inputs,
                protected_words,
                max_source_rows,
                allow_misaligned,
            },
            NO_TRANSLATION,
            Duration::ZERO,
            NodeCaptureMode::Compact,
        )
    }
}

/// Runs a fresh request whose untrusted advice ends in the fixed target M
/// counts. The first run counts M instructions without writing a trace. The
/// second run sees the natural counts as its footer so the guest adds the
/// canonical padding. The returned device retains the exact advice it ran.
pub fn execute_fresh_node(
    program: &BinaryJoltProgram,
    mut request: NativeNodeRequest<'_>,
    target: [u64; MOpcode::ALL.len()],
) -> Result<TraceOutput<NativeNodeTrace>, TranspileError> {
    let footer_at = request
        .inputs
        .untrusted_advice
        .len()
        .checked_sub(size_of::<[u64; MOpcode::ALL.len()]>())
        .ok_or(TranspileError::TraceLog(
            "native node advice has no M-count footer",
        ))?;
    if !request.inputs.untrusted_advice[footer_at..]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(target)
        .all(|(word, count)| *word == count.to_le_bytes())
    {
        return Err(TranspileError::TraceLog(
            "fresh node requires the target M-count footer",
        ));
    }
    let (native, translation, cache_lookup) = prepare_node(program, &request)?;
    let first = native.capture_node(
        program,
        NodeCapture {
            inputs: request.inputs.clone(),
            protected_words: request.protected_words.clone(),
            max_source_rows: request.max_source_rows,
            allow_misaligned: request.bytecode.configuration().zicclsm(),
        },
        translation,
        cache_lookup,
        NodeCaptureMode::Count,
    )?;
    let counts = first.trace.m_counts;
    if first.device.panic
        || first.device.inputs != request.inputs.inputs
        || first.device.untrusted_advice != request.inputs.untrusted_advice
        || first.device.trusted_advice != request.inputs.trusted_advice
        || counts
            .iter()
            .zip(target)
            .any(|(&count, limit)| count > limit)
    {
        return Err(TranspileError::TraceLog("native node counting pass failed"));
    }
    for (word, count) in request.inputs.untrusted_advice[footer_at..]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(counts)
    {
        *word = count.to_le_bytes();
    }
    let mut result = native.capture_node(
        program,
        request.into(),
        translation,
        cache_lookup,
        NodeCaptureMode::Replay,
    )?;
    if result.device.panic
        || result.device.inputs != first.device.inputs
        || result.device.trusted_advice != first.device.trusted_advice
        || result.device.outputs != first.device.outputs
        || result.trace.m_counts != target
    {
        return Err(TranspileError::TraceLog(
            "native node padding changed its output or M count",
        ));
    }
    result.trace.calibration = Some(NativeNodeCalibration {
        natural_m_counts: counts,
        timings: first.trace.execution,
    });
    Ok(result)
}

impl TranspiledProgram {
    fn capture_node(
        &self,
        image: &BinaryJoltProgram,
        request: NodeCapture,
        translation: CompileTimings,
        cache_lookup: Duration,
        mode: NodeCaptureMode,
    ) -> Result<TraceOutput<NativeNodeTrace>, TranspileError> {
        let start = Instant::now();
        let mut execution = self.initialize_bound(image, request.inputs)?;
        let cpu = &mut execution.cpu;
        cpu.ram.source_protected_words = request.protected_words;
        cpu.ram.source_misaligned_accesses = request.allow_misaligned;
        let capture = mode != NodeCaptureMode::Count;
        let compact = if mode == NodeCaptureMode::Compact {
            let device = &cpu.ram.jolt_device;
            let lowest = device.memory_layout.get_lowest_address();
            if lowest >= device.memory_layout.output_start {
                return Err(TranspileError::TraceLog(
                    "native node RAM word zero is writable",
                ));
            }
            Some(CompactNodeTrace {
                ram_zero: u64::from_le_bytes(std::array::from_fn(|byte| {
                    device.load(lowest + byte as u64)
                })),
                final_memory: None,
            })
        } else {
            None
        };
        let checkpoint_rows = if compact.is_some() {
            NATIVE_NODE_LANE_ROWS
        } else {
            CHUNK
        };
        let mut checkpoints = vec![NativeNodeCheckpoint::capture(cpu, 0, 0)];
        let mut next_checkpoint = checkpoint_rows;
        let program = &execution.program;
        let dimensions = &mut execution.dimensions;
        let mut words = Vec::new();
        let mut second_words = Vec::new();
        let mut log = NodeLog::new(cpu, &program.table)?;
        let mut extension_rows = Vec::new();
        let mut step_second_words = Vec::new();
        let mut calls = CallRecords::new(mode == NodeCaptureMode::Replay);
        let setup = start.elapsed();
        let start = Instant::now();
        loop {
            let remaining = request
                .max_source_rows
                .checked_sub(dimensions.trace_length)
                .ok_or(TranspileError::RowLimit(request.max_source_rows))?;
            let (budget, spare) = if capture {
                let budget = remaining.min(next_checkpoint - dimensions.trace_length);
                words.reserve(budget);
                (
                    budget,
                    words.spare_capacity_mut().as_mut_ptr().cast::<u64>(),
                )
            } else {
                (remaining, std::ptr::null_mut())
            };
            log.next = spare;
            let stop = self.run_native(
                program,
                cpu,
                dimensions,
                NativeOutput::Node(&mut log),
                budget,
            )?;
            if capture {
                // SAFETY: the translation advances next only when it writes a word,
                // at most once per ordinary source row, within the reserved capacity.
                unsafe { words.set_len(words.len() + log.next.offset_from(spare) as usize) };
            }
            match stop {
                NativeStop::Finished => break,
                NativeStop::Budget if remaining == 0 => {
                    return Err(TranspileError::RowLimit(request.max_source_rows));
                }
                NativeStop::Budget => {}
                NativeStop::Call => {
                    let pc = cpu.read_pc();
                    let index = program
                        .table
                        .lookup(pc)
                        .ok_or(SourceTraceError::PcOutsideProgram { pc })?;
                    if program.instructions[index as usize].is_pair() {
                        if dimensions.trace_length == request.max_source_rows {
                            return Err(TranspileError::RowLimit(request.max_source_rows));
                        }
                        let cycle = dimensions.trace_length as u64;
                        program.execute_nonmemory_with_gf(
                            cpu,
                            index,
                            pc,
                            gf128::multiply,
                            capture.then_some((cycle, &mut calls)),
                        )?;
                        cpu.trace_len += 1;
                        dimensions.trace_length += 1;
                    } else {
                        if dimensions.trace_length == request.max_source_rows {
                            return Err(TranspileError::RowLimit(request.max_source_rows));
                        }
                        let _ = program.run_steps(
                            cpu,
                            dimensions,
                            if capture {
                                RowSink::WithSecondWords {
                                    rows: &mut extension_rows,
                                    second_words: &mut step_second_words,
                                    calls: &mut calls,
                                }
                            } else {
                                RowSink::Discard
                            },
                            Some(1),
                        )?;
                        if dimensions.trace_length > request.max_source_rows {
                            return Err(TranspileError::RowLimit(request.max_source_rows));
                        }
                        if compact.is_some() && !step_second_words.is_empty() {
                            return Err(TranspileError::TraceLog(
                                "unexpected native node extension row",
                            ));
                        }
                        second_words.append(&mut step_second_words);
                        let port = program.table.lookup(pc).is_some_and(|index| {
                            program.instructions[index as usize].port_call().is_some()
                        });
                        if port {
                            // The port row logs no RAM word; its record keeps the call's words.
                            extension_rows.clear();
                        } else if compact.is_some() {
                            return Err(TranspileError::TraceLog(
                                "native node extension did not log a Keccak call",
                            ));
                        } else {
                            words.extend(extension_rows.drain(..).filter_map(|row| {
                                match row.ram_access() {
                                    RamAccess::Read(read) => Some(read.value),
                                    RamAccess::Write(write) => Some(write.pre_value),
                                    RamAccess::NoOp => None,
                                }
                            }));
                        }
                    }
                }
            }
            if capture && dimensions.trace_length >= next_checkpoint {
                checkpoints.push(NativeNodeCheckpoint::capture(
                    cpu,
                    dimensions.trace_length,
                    words.len(),
                ));
                next_checkpoint = dimensions.trace_length.saturating_add(checkpoint_rows);
            }
        }
        log.finish_ram(cpu, dimensions);
        if dimensions.trace_length == 0
            || checkpoints
                .last()
                .is_none_or(|last| last.row != dimensions.trace_length)
        {
            checkpoints.push(NativeNodeCheckpoint::capture(
                cpu,
                dimensions.trace_length,
                words.len(),
            ));
        }
        let execute = start.elapsed();
        let start = Instant::now();
        let mut trace = NativeNodeTrace {
            program: Arc::clone(program),
            checkpoints,
            words,
            second_words,
            ports: calls.ports,
            gf_pairs: calls.gf_pairs,
            records: calls.execution,
            compact,
            rows: dimensions.trace_length,
            m_counts: log.m_counts,
            calibration: None,
            final_pc: cpu.read_pc(),
            translation,
            cache_lookup,
            execution: RunTimings {
                setup,
                execute,
                finalize: Duration::ZERO,
            },
        };
        let mut output = if mode == NodeCaptureMode::Replay {
            execution.into_output(trace)
        } else {
            let (tape, memory, io_gap, device) = execution.cpu.finish();
            if let Some(compact) = &mut trace.compact {
                compact.final_memory = Some(NativeNodeFinalMemory { memory, io_gap });
            }
            TraceOutput::with_dimensions(
                execution.dimensions,
                trace,
                device,
                None,
                Some(tape.into_bytes()),
            )
        };
        output.trace.execution.finalize = start.elapsed();
        Ok(output)
    }
}

impl NativeNodeTrace {
    pub fn checkpoints(&self) -> &[NativeNodeCheckpoint] {
        &self.checkpoints
    }

    /// Old words in capture order.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    pub fn ports(&self) -> &[PortCycle] {
        &self.ports
    }

    pub fn compact_lanes(&self) -> Option<impl ExactSizeIterator<Item = NativeNodeLane<'_>>> {
        let compact = self.compact.as_ref()?;
        Some(self.checkpoints.windows(2).map(move |pair| {
            let [start, end] = [pair[0], pair[1]];
            NativeNodeLane {
                start: start.boundary(compact.ram_zero),
                end: end.boundary(compact.ram_zero),
                old_words: &self.words[start.word..end.word],
                reached_guest_end: end.row == self.rows,
            }
        }))
    }

    /// Builds the final proof RAM from the executed backing and captured device.
    /// Supply the device before moving out its advice. Word zero is at the
    /// layout's lowest address, and unused words are zero-padded to `words`.
    pub fn take_compact_final_ram(
        &mut self,
        layout: &MemoryLayout,
        words: usize,
        device: &JoltDevice,
    ) -> Result<Vec<u64>, TranspileError> {
        let memory = self
            .compact
            .as_ref()
            .and_then(|compact| compact.final_memory.as_ref())
            .ok_or(TranspileError::TraceLog("missing compact node final RAM"))?;
        let invalid = || TranspileError::TraceLog("invalid compact node final RAM geometry");
        if layout != &device.memory_layout || !words.is_power_of_two() {
            return Err(invalid());
        }
        let index_of = |address| {
            usize::try_from(
                layout
                    .remapped_word_address(address)
                    .map_err(|_| invalid())?,
            )
            .map_err(|_| invalid())
        };
        let (ram, touched) = memory.memory.flat_parts();
        let start = index_of(RAM_START_ADDRESS)?;
        let end = start
            .checked_add(touched)
            .filter(|&end| end <= words)
            .ok_or_else(invalid)?;
        let mut final_ram = vec![0; words];
        final_ram[start..end].copy_from_slice(&ram[..touched]);
        for (address, byte) in final_memory_image(&memory.io_gap, Vec::new()).bytes {
            let word = final_ram.get_mut(index_of(address)?).ok_or_else(invalid)?;
            *word |= u64::from(byte) << (8 * (address & 7));
        }
        for (address, bytes) in [
            (layout.trusted_advice_start, &device.trusted_advice),
            (layout.untrusted_advice_start, &device.untrusted_advice),
            (layout.input_start, &device.inputs),
            (layout.output_start, &device.outputs),
        ] {
            let start = index_of(address)?;
            let end = start
                .checked_add(bytes.len().div_ceil(8))
                .ok_or_else(invalid)?;
            let destination = final_ram.get_mut(start..end).ok_or_else(invalid)?;
            let (full, tail) = bytes.as_chunks::<8>();
            for (target, &source) in destination.iter_mut().zip(full) {
                *target = u64::from_le_bytes(source);
            }
            if !tail.is_empty() {
                let mut last = [0; 8];
                last[..tail.len()].copy_from_slice(tail);
                destination[full.len()] = u64::from_le_bytes(last);
            }
        }
        if let Some(compact) = &mut self.compact {
            compact.final_memory = None;
        }
        Ok(final_ram)
    }

    /// Reconstructs one span without accessing guest RAM. Each worker can
    /// expand a different span directly into its destination.
    pub fn expand_chunk(
        &self,
        chunk: usize,
        mut emit: impl FnMut(SourceTraceRow),
    ) -> Result<(), SourceExecutionError> {
        let [start, end] = self
            .checkpoints
            .get(chunk..)
            .and_then(|rest| rest.first_chunk())
            .ok_or(TraceError::Backend(
                "native node chunk index is out of bounds",
            ))?;
        let mut words = self.words[start.word..end.word].iter().copied();
        let mut word = || {
            words
                .next()
                .ok_or(TraceError::Backend("native node log ended inside a row"))
        };
        let second_start = self
            .second_words
            .partition_point(|second| second.row < start.row as u64);
        let second_end = self
            .second_words
            .partition_point(|second| second.row < end.row as u64);
        let mut second_words = self.second_words[second_start..second_end].iter().copied();
        let mut cpu = Cpu::new(Box::new(DummyTerminal::default()));
        cpu.update_pc(start.pc);
        for (dst, &src) in cpu.x.iter_mut().zip(&start.registers) {
            *dst = src as i64;
        }
        let mut cycle = start.row;
        while cycle < end.row {
            let pc = cpu.read_pc();
            let index = self
                .program
                .table
                .lookup(pc)
                .ok_or(SourceTraceError::PcOutsideProgram { pc })?;
            let instruction = &self.program.instructions[index as usize];
            let operands = instruction.operands;
            let read = |register| RegisterRead {
                register,
                value: cpu.read_register(register) as u64,
            };
            let rs1 = operands.rs1.map(read);
            let rs2 = operands.rs2.map(read);
            let rd_pre = operands.rd.map(|r| cpu.read_register(r) as u64);
            let access = match instruction.access() {
                None if instruction.port_call().is_some() => {
                    cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
                    RamAccess::NoOp
                }
                None => {
                    self.program.execute_nonmemory_with_gf(
                        &mut cpu,
                        index,
                        pc,
                        gf128::multiply,
                        None,
                    )?;
                    RamAccess::NoOp
                }
                Some(access) => {
                    cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
                    let ea = rs1.map_or(0, |r| r.value).wrapping_add(operands.imm as u64);
                    let address = ea & !7;
                    let old = word()?;
                    let offset = ea & 7;
                    match access {
                        MemoryAccess::Load { width, extend } => {
                            let second = if offset + u64::from(width.bytes()) > 8 {
                                let second = second_words
                                    .next()
                                    .filter(|word| word.row == cycle as u64)
                                    .ok_or(TraceError::Backend(
                                        "native node straddle missing second word",
                                    ))?;
                                Some(second.pre_value)
                            } else {
                                None
                            };
                            if let Some(rd) = operands.rd {
                                let value = extend(width.extract(old, offset, second));
                                cpu.write_register(usize::from(rd), value);
                            }
                            RamAccess::Read(RamRead {
                                address,
                                value: old,
                            })
                        }
                        MemoryAccess::Store { width } => {
                            if offset + u64::from(width.bytes()) > 8 {
                                let _ = second_words
                                    .next()
                                    .filter(|word| word.row == cycle as u64)
                                    .ok_or(TraceError::Backend(
                                        "native node straddle missing second word",
                                    ))?;
                            }
                            let value = rs2.map_or(0, |r| r.value) & width.mask();
                            RamAccess::Write(RamWrite {
                                address,
                                pre_value: old,
                                post_value: width.merge(old, offset, value),
                            })
                        }
                    }
                }
            };
            cpu.x[0] = 0;
            let rd = operands
                .rd
                .zip(rd_pre)
                .map(|(register, pre_value)| RegisterWrite {
                    register,
                    pre_value,
                    post_value: cpu.read_register(register) as u64,
                });
            emit(SourceTraceRow::new(
                index,
                pc,
                cpu.read_pc(),
                RegisterState { rs1, rs2, rd },
                access,
            ));
            cycle += 1;
        }
        if words.next().is_some()
            || second_words.next().is_some()
            || cycle != end.row
            || cpu.read_pc() != end.pc
            || cpu
                .x
                .iter()
                .zip(&end.registers)
                .any(|(&actual, &expected)| actual as u64 != expected)
        {
            return Err(
                TraceError::Backend("native node log differs from its next checkpoint").into(),
            );
        }
        Ok(())
    }

    fn expand_rows(&self) -> Result<Vec<SourceTraceRow>, SourceExecutionError> {
        let mut rows = Vec::with_capacity(self.rows);
        let mut tail = &mut rows.spare_capacity_mut()[..self.rows];
        let mut spans = Vec::with_capacity(self.checkpoints.len() - 1);
        for pair in self.checkpoints.windows(2) {
            let (span, rest) = tail.split_at_mut(pair[1].row - pair[0].row);
            spans.push(span);
            tail = rest;
        }
        spans
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk, span)| {
                let mut count = 0;
                self.expand_chunk(chunk, |row| {
                    if let Some(slot) = span.get_mut(count) {
                        let _ = slot.write(row);
                    }
                    count += 1;
                })?;
                if count == span.len() {
                    Ok(())
                } else {
                    Err(SourceExecutionError::Trace(TraceError::Backend(
                        "native node span emitted the wrong row count",
                    )))
                }
            })?;
        // SAFETY: each worker wrote every element of its disjoint span.
        unsafe { rows.set_len(self.rows) };
        Ok(rows)
    }

    /// CPU witness adapters consume this form.
    pub fn expand_keccak(&self) -> Result<KeccakTrace, SourceExecutionError> {
        let rows = self.expand_rows()?;
        Ok(KeccakTrace {
            rows,
            second_words: self.second_words.clone(),
            ports: self.ports.clone(),
            gf_pairs: self.gf_pairs.clone(),
            records: self.records.clone(),
        })
    }

    /// Consumes the captured trace and moves precompile records without cloning.
    pub fn into_keccak(self) -> Result<KeccakTrace, SourceExecutionError> {
        let rows = self.expand_rows()?;
        let Self {
            second_words,
            ports,
            gf_pairs,
            records,
            ..
        } = self;
        Ok(KeccakTrace {
            rows,
            second_words,
            ports,
            gf_pairs,
            records,
        })
    }
}
