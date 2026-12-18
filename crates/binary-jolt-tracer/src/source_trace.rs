#[cfg(feature = "transpile-experimental")]
use binary_jolt_isa::{BinaryMultiply, PortCall};
use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};
#[cfg(feature = "transpile-experimental")]
use jolt_program::ProgramError;
#[cfg(feature = "transpile-experimental")]
use std::thread::{available_parallelism, scope};
use std::{collections::BTreeSet, mem::MaybeUninit, sync::Arc};
use std::{num::NonZeroUsize, ops::Range};

use binary_jolt_arith::{Configuration, MemoryCall};
use binary_jolt_isa::{
    DecodeMode, PortFixture, PortWords, Profile, SecondWord, SourceExecutionError,
    SourceTraceError, SourceTraceRow,
};
use common::{jolt_device::JoltDevice, protected_words::ProtectedWords};
use jolt_program::execution::{
    ExecutionDimensions, JoltProgram, TraceError, TraceInputs, TraceOutput,
};
use jolt_program::preprocess::ram::code_region;
use jolt_riscv::{RamAccess, RamWrite, SourceInstruction};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};

use tracer::{emulator::io_gap::final_memory_image, instruction::Instruction};

#[cfg(feature = "trace-timing")]
use std::time::Instant;
#[cfg(feature = "trace-timing")]
pub use timing::{measure_source, SourceMeasurements};
#[cfg(feature = "trace-timing")]
use timing::{Shared, TimedSink};

#[cfg(feature = "trace-timing")]
mod timing;

/// Traces source instructions without virtual-sequence expansion.
///
/// Decoding uses Binary Jolt's base profile unless `with_profile` selects another uncompressed
/// profile, and defaults to strict decoding. The run stops before the first
/// halt it reaches, `jolt.success` or `ebreak`, and neither executes nor records
/// it; the device's panic bit is then 1 exactly when that halt is `ebreak`. A
/// row budget that ends just before a halt also ends the run. Executing ECALL
/// is rejected, and so is any other fixed point (`EndedWithoutHalt`): a row that
/// leaves the PC unchanged when re-running its instruction would stall again
/// (`JoltInstructionRow::self_jump_repeats`, the rule of `Cpu::tick`).
/// Fetches must name decoded instructions, accesses are aligned unless explicitly
/// enabled with `with_misaligned_accesses`, the I/O gap `[io_end, RAM_START_ADDRESS)`
/// is zero-initialized read/write memory, and stores must preserve the doublewords
/// in the code interval. Rows capture old operands and aligned RAM doublewords,
/// including x0 loads.
/// Text spans above 256 MiB are rejected before emulator construction. The
/// memory configuration must cover the loaded image, as for `TracerBackend`.
/// In either decode mode, initial RAM must equal the decoded image everywhere:
/// the last `memory_init` entry wins, absent image bytes are zero, and RAM outside
/// its allocation is zero. At trace start, before any row, a difference returns
/// `ImageMismatch` at its lowest address. This checks the emulator's memory;
/// it is not a constraint on a proof.
#[derive(Default, Debug, Clone)]
pub struct SourceTracerBackend {
    row_capacity: usize,
    streaming_rows: Option<NonZeroUsize>,
    program_end_limit: Option<u64>,
    protected_words: Option<ProtectedWords>,
    decode_mode: DecodeMode,
    profile: Option<Profile>,
    misaligned_accesses: bool,
    /// Registered port-call PCs and calls; `Some` exactly for a port key.
    port_calls: Option<Vec<(u64, MemoryCall)>>,
    #[cfg(any(test, feature = "test-utils"))]
    chunk_size: Option<usize>,
}

mod bigint;
#[cfg(any(test, feature = "test-utils"))]
mod chunk_rows;
mod decode;
mod image;
pub(crate) use image::SourceCpu;
pub(crate) mod checkpoint;
pub(crate) mod ram;
use ram::{AccessWidth, RamWords};
mod keccak;
mod memory;
mod memory_call;
mod parallel;

pub(crate) use decode::{DecodedInstruction, MemoryAccess};
use jolt_riscv::SourceInstructionKind as Kind;
pub use keccak::KeccakTrace;
pub(crate) use memory_call::port_scratch;
use memory_call::MemoryBlocks;
#[cfg(all(test, feature = "transpile-experimental"))]
pub(crate) use memory_call::MALFORM_PORT;
pub(crate) use memory_call::{CallRecords, PortCapture};
pub mod segment;
mod sink;
use segment::ram_version::{DirtyPages, ScheduleMemory};
use segment::replay::{compile_replay_slice, ReplayInst};
#[cfg(feature = "transpile-experimental")]
use segment::step::Live;
use segment::StepObserver;

pub use sink::{SourceChunk, SourceChunkSink, SourceSinkError};

use parallel::OrderedChunks;
#[cfg(test)]
use parallel::ScheduleHook;
use sink::CollectRows;

pub(crate) const CHUNK: usize = 1 << 18;

impl SourceTracerBackend {
    /// Reserves space for this many rows before execution; otherwise capacity
    /// grows amortised. The default hint is zero.
    ///
    /// At trace start in either mode, checks the emulator's RAM against the
    /// decoded image everywhere. Later image entries win and absent image bytes
    /// or RAM outside its allocation count as zero. The lowest difference
    /// returns `ImageMismatch` before any row; this is a runtime memory check,
    /// not a constraint on a proof.
    pub fn with_row_capacity(rows: usize) -> Self {
        Self {
            row_capacity: rows,
            ..Self::default()
        }
    }

    /// Executes and delivers one source chunk at a time, without replay workers
    /// or queued checkpoints. The synchronous sink may still use Rayon for proving.
    /// Source-row staging is bounded by `rows`, independently of total execution.
    /// This option affects `trace_into` only; vector tracing keeps its chunk geometry.
    pub fn with_streaming_rows(mut self, rows: NonZeroUsize) -> Self {
        self.streaming_rows = Some(rows);
        self
    }

    /// Selects how executable sections containing data words are decoded.
    ///
    /// Rows index the instruction list returned by `decode_elf_with_mode` with
    /// the backend's profile and this same mode; consumers must resolve indices
    /// with that profile and mode.
    /// The mode matters only for an image rejected by strict decoding. A fetch
    /// of an omitted word returns `PcOutsideProgram`. Loads can read holes.
    /// Stores preserve every word in the interval between the first and last
    /// decoded instructions, including holes inside that interval.
    ///
    /// `DecodeMode` changes static decoding only. The emulator's own fetch,
    /// `TracerBackend`, the native x86 backend and expanded chunk replay do not
    /// consult it and provide no such fetch guarantee.
    pub fn with_decode_mode(mut self, mode: DecodeMode) -> Self {
        self.decode_mode = mode;
        self
    }

    /// Selects the decode profile; the default is Binary Jolt's base profile. Rows index the
    /// instruction list `decode_elf_with_mode` returns with this profile.
    pub fn with_profile(mut self, profile: Profile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Requires all decoded ELF sections to end at or below this exclusive
    /// address before the emulator is created.
    pub fn with_program_end_limit(mut self, end: u64) -> Self {
        self.program_end_limit = Some(end);
        self
    }

    /// Selects value-preserving writes under an advised execution's checked mask.
    /// The caller derives the mask from its authenticated program and memory layout.
    pub fn with_protected_words(mut self, words: ProtectedWords) -> Self {
        self.protected_words = Some(words);
        self
    }

    /// Enables misaligned data accesses on this source backend only. The default
    /// returns `MisalignedAccess` before the failing instruction touches memory.
    pub fn with_misaligned_accesses(mut self, enabled: bool) -> Self {
        self.misaligned_accesses = enabled;
        self
    }

    /// Returns source rows and the ordered second doublewords of straddling
    /// accesses. Each record's index refers to the returned source-row vector.
    pub fn trace_with_second_words(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<(TraceOutput<Vec<SourceTraceRow>>, Vec<SecondWord>), SourceExecutionError> {
        let output = self
            .trace_into(program, inputs, CollectRows::new(self.row_capacity))
            .map_err(|error| match error {
                SourceSinkError::Trace(error) => error,
                SourceSinkError::Sink(never) => match never {},
            })?;
        let TraceOutput {
            dimensions,
            trace: (rows, second_words),
            device,
            final_memory,
            advice_tape,
        } = output;
        Ok((
            TraceOutput::with_dimensions(dimensions, rows, device, final_memory, advice_tape),
            second_words,
        ))
    }

    /// Traces exactly as [Self::trace] does, including its errors,
    /// dimensions, device, final memory and advice tape, but hands the rows to
    /// `sink` in ordered chunks instead of one vector. Chunks default to `2^18`
    /// rows; `with_streaming_rows` selects a bound. The row capacity hint is unused.
    /// With one Rayon thread, the execution pass records and pushes every chunk.
    /// With an explicit streaming window, it records every chunk on its own
    /// thread, a bounded number of chunks ahead of the one being pushed.
    /// Otherwise it pushes chunk zero, and the shared chunk scheduler replays
    /// later chunks into owned rows, pushing each when every earlier chunk has
    /// been pushed. While chunks are pushed, the next execution pass step may
    /// run on another Rayon worker. `finish` receives the execution pass's
    /// dimensions; its output becomes the returned trace.
    /// A memory call is atomic: a chunk ends at the first instruction boundary
    /// at or after the chunk length, and carries the records of its calls.
    /// A port key's chunks arrive through `SourceChunkSink::push_with_ports`.
    pub fn trace_into<S: SourceChunkSink>(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        sink: S,
    ) -> Result<TraceOutput<S::Output>, SourceSinkError<S::Error>> {
        let execution = self
            .start_execution(program, inputs)
            .map_err(SourceSinkError::Trace)?;
        self.stream(execution, sink, self.port_calls.is_some())
    }

    /// Executes the host port fixture and delivers its facts through
    /// `SourceChunkSink::push_with_ports`.
    pub fn trace_ports_into<S: SourceChunkSink>(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        fixture: PortFixture,
        sink: S,
    ) -> Result<TraceOutput<S::Output>, SourceSinkError<S::Error>> {
        let execution = self
            .start_execution_mode(program, inputs, Some(fixture.profile()), None)
            .map_err(SourceSinkError::Trace)?;
        self.stream(execution, sink, true)
    }

    fn stream<S: SourceChunkSink>(
        &self,
        mut execution: SourceExecution,
        sink: S,
        ports: bool,
    ) -> Result<TraceOutput<S::Output>, SourceSinkError<S::Error>> {
        #[cfg(feature = "trace-timing")]
        let sink = TimedSink {
            sink,
            measurements: execution.program.measurements.clone(),
        };
        let chunk_size = self
            .streaming_rows
            .map_or_else(|| self.chunk_size(), NonZeroUsize::get);
        let mut chunks = OrderedChunks::new(sink, ports);
        if rayon::current_num_threads() == 1 {
            while chunks.record(&mut execution, chunk_size)? {}
        } else if self.streaming_rows.is_some() {
            chunks.record_ahead(&mut execution, chunk_size)?;
        } else {
            execution.schedule(&mut chunks, chunk_size)?;
        }
        #[cfg(feature = "trace-timing")]
        timing::update(&execution.program.measurements, |m| {
            m.source_done = Some(Instant::now());
        });
        let trace = chunks
            .sink
            .finish(execution.dimensions)
            .map_err(SourceSinkError::Sink)?;
        Ok(execution.into_output(trace))
    }

    /// Executes the production source step without constructing any source rows.
    /// The benchmark callback sees each ordinary instruction's data-word
    /// access, or `RamAccess::NoOp` when the instruction has none. Memory calls
    /// execute without emitting their synthetic lanes or witness records.
    #[cfg(feature = "trace-timing")]
    pub fn execute_observed(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        observe: impl FnMut(RamAccess),
    ) -> Result<TraceOutput<()>, SourceExecutionError> {
        let mut execution = self.start_execution(program, inputs)?;
        let _ = execution.program.run_steps_inner::<false>(
            &mut execution.cpu,
            &mut execution.dimensions,
            |_, _| {},
            None,
            None,
            observe,
        )?;
        #[cfg(feature = "trace-timing")]
        timing::update(&execution.program.measurements, |m| {
            m.instruction_visits += execution.dimensions.trace_length as u64;
            m.source_done = Some(Instant::now());
        });
        Ok(execution.into_output(()))
    }

    /// Runs the existing execution-pass/replay scheduler even on a one-worker pool.
    /// This measurement entry point leaves the production dispatch unchanged.
    #[cfg(feature = "trace-timing")]
    pub fn trace_parallel(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<Vec<SourceTraceRow>>, SourceExecutionError> {
        let mut execution = self.start_execution(program, inputs)?;
        let rows = execution.run_parallel(self.row_capacity, self.chunk_size())?;
        timing::update(&execution.program.measurements, |m| {
            m.source_done = Some(Instant::now());
        });
        Ok(execution.into_output(rows))
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn native_table(
        &self,
        instructions: &[Instruction],
    ) -> Result<InstructionTable, SourceExecutionError> {
        let mut table = InstructionTable::new(instructions)?;
        table.port_calls = memory_call::port_plan(
            &table,
            instructions,
            self.port_calls.as_deref().unwrap_or_default(),
        )?;
        Ok(table)
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn port_calls_slice(&self) -> &[(u64, MemoryCall)] {
        self.port_calls.as_deref().unwrap_or_default()
    }

    fn start_execution(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<SourceExecution, SourceExecutionError> {
        self.start_execution_mode(program, inputs, None, None)
    }

    // The new emulator has no protected words to reuse.
    #[expect(clippy::assigning_clones)]
    fn start_execution_mode(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        port_profile: Option<Profile>,
        scout: Option<ScoutInput<'_>>,
    ) -> Result<SourceExecution, SourceExecutionError> {
        if let Some(profile) = port_profile {
            if profile.supports_compressed() {
                return Err(TraceError::Backend(
                    "source port fixture requires four-byte text slots",
                )
                .into());
            }
        }
        let mut execution = SourceExecution::with_profile(
            program,
            inputs,
            self.decode_mode,
            port_profile
                .or(self.profile)
                .unwrap_or_else(|| Configuration::RV64I.source_profile()),
            MemoryBlocks {
                ports: self.port_calls.as_deref().unwrap_or_default(),
                fixture: port_profile.is_some(),
            },
            self.program_end_limit,
            scout,
        )?;
        execution.cpu.ram.source_misaligned_accesses = self.misaligned_accesses;
        execution.cpu.ram.source_protected_words = self.protected_words.clone();
        Ok(execution)
    }

    #[cfg_attr(
        not(any(test, feature = "test-utils")),
        expect(clippy::unused_self, reason = "only tests override the chunk size")
    )]
    fn chunk_size(&self) -> usize {
        #[cfg(any(test, feature = "test-utils"))]
        if let Some(chunk_size) = self.chunk_size {
            return chunk_size;
        }
        CHUNK
    }

    pub fn trace(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<Vec<SourceTraceRow>>, SourceExecutionError> {
        let mut execution = self.start_execution(program, inputs)?;
        let rows = execution.rows(self.row_capacity, self.chunk_size())?;
        #[cfg(feature = "trace-timing")]
        timing::update(&execution.program.measurements, |m| {
            m.source_done = Some(Instant::now());
        });
        Ok(execution.into_output(rows))
    }
}

pub(crate) struct InstructionTable {
    base: u64,
    slots: Vec<u32>,
    code_words: Range<usize>,
    /// Validated PCs of registered one-row port calls.
    port_calls: BTreeSet<u64>,
}

impl InstructionTable {
    const EMPTY: u32 = u32::MAX;
    const MAX_SPAN: u64 = 1 << 28;

    pub(crate) fn new(instructions: &[Instruction]) -> Result<Self, SourceTraceError> {
        let mut base = u64::MAX;
        let mut highest = None::<u64>;
        for instruction in instructions {
            let addr = instruction.address();
            base = base.min(addr);
            highest = Some(highest.map_or(addr, |h| h.max(addr)));
        }
        let base = if highest.is_some() { base } else { 0 };
        let span = match highest {
            Some(highest) => highest
                .checked_add(INSTRUCTION_BYTES)
                .and_then(|end| end.checked_sub(base))
                .unwrap_or(u64::MAX),
            None => 0,
        };
        if span > Self::MAX_SPAN {
            return Err(SourceTraceError::ProgramTextTooLarge { span });
        }
        let code_words = match highest {
            Some(highest) => {
                let start = usize::try_from(base / 8)
                    .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
                let end = highest
                    .checked_add(INSTRUCTION_BYTES)
                    .and_then(|end| usize::try_from(end.div_ceil(8)).ok())
                    .ok_or(SourceTraceError::ProgramTextTooLarge { span })?;
                start..end
            }
            None => code_region(std::iter::empty(), 0)
                .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?,
        };
        let mut slots = vec![Self::EMPTY; Stride::FULL.slots(span) as usize];
        for (index, instruction) in instructions.iter().enumerate() {
            let slot = u32::try_from(Stride::FULL.slots(instruction.address() - base))
                .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
            let index =
                u32::try_from(index).map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
            slots[slot as usize] = index;
        }
        Ok(Self {
            base,
            slots,
            code_words,
            port_calls: BTreeSet::new(),
        })
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn port_calls(&self) -> &BTreeSet<u64> {
        &self.port_calls
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<u32>()
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn native_call(&self, instruction: &Instruction) -> bool {
        let pc = instruction.address();
        let source = instruction.source_instruction();
        self.port_calls.contains(&pc)
            || source
                .row()
                .inline
                .and_then(BinaryMultiply::from_key)
                .is_some()
    }

    /// Selects the one-row port operation for a registered port call, or for
    /// every call under the host port fixture.
    pub(crate) fn decode(&self, instruction: Instruction, fixture: bool) -> DecodedInstruction {
        let port = fixture || self.port_calls.contains(&instruction.address());
        DecodedInstruction::new(instruction, port)
    }

    pub(crate) fn code_end(&self) -> u64 {
        (self.code_words.end as u64).saturating_mul(8)
    }

    #[inline]
    pub(crate) fn lookup(&self, pc: u64) -> Option<u32> {
        let offset = pc.wrapping_sub(self.base);
        if !Stride::FULL.is_text_pc(offset) {
            return None;
        }
        self.slots
            .get(usize::try_from(Stride::FULL.slots(offset)).ok()?)
            .copied()
            .filter(|index| *index != Self::EMPTY)
    }

    #[inline]
    fn changes_protected_code(&self, write: RamWrite) -> bool {
        write.pre_value != write.post_value
            && usize::try_from(write.address / 8).is_ok_and(|word| self.code_words.contains(&word))
    }
}

/// Only `WithSecondWords` retains port facts and precompile records.
pub(crate) enum RowSink<'a> {
    Vec(&'a mut Vec<SourceTraceRow>),
    WithSecondWords {
        rows: &'a mut Vec<SourceTraceRow>,
        second_words: &'a mut Vec<SecondWord>,
        calls: &'a mut CallRecords,
    },
    Window(&'a mut [MaybeUninit<SourceTraceRow>]),
    DiscardDirty(&'a mut DirtyPages),
    #[cfg(feature = "transpile-experimental")]
    Discard,
}

pub(crate) struct SourceProgram {
    #[cfg(feature = "trace-timing")]
    pub(crate) measurements: Option<Shared>,
    pub(crate) instructions: Vec<DecodedInstruction>,
    pub(in crate::source_trace) compiled: Arc<[ReplayInst]>,
    pub(crate) table: InstructionTable,
}

pub(crate) struct SourceExecution {
    pub(crate) program: Arc<SourceProgram>,
    pub(crate) cpu: SourceCpu,
    pub(crate) dimensions: ExecutionDimensions,
    #[cfg(test)]
    schedule_hook: Option<ScheduleHook>,
}

struct ScoutInput<'a> {
    device: JoltDevice,
    image: Option<&'a [(u64, u64)]>,
    cached: Option<(&'a [SourceInstruction], u64, u64)>,
}

impl SourceExecution {
    #[cfg(any(test, feature = "transpile-experimental"))]
    pub(crate) fn new(
        program: &JoltProgram,
        inputs: TraceInputs,
        mode: DecodeMode,
    ) -> Result<Self, SourceExecutionError> {
        Self::with_profile(
            program,
            inputs,
            mode,
            Configuration::RV64I.source_profile(),
            MemoryBlocks::default(),
            None,
            None,
        )
    }

    fn with_profile(
        program: &JoltProgram,
        inputs: TraceInputs,
        mode: DecodeMode,
        profile: Profile,
        memory_blocks: MemoryBlocks<'_>,
        program_end_limit: Option<u64>,
        scout: Option<ScoutInput<'_>>,
    ) -> Result<Self, SourceExecutionError> {
        #[cfg(feature = "trace-timing")]
        let measurements = timing::current();
        #[cfg(feature = "trace-timing")]
        timing::update(&measurements, |m| m.source_started = Some(Instant::now()));
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes.into());
        }
        let (instructions, memory_init, program_end, entry) =
            tracing::info_span!("continuation.block.pre.tracer_decode")
                .in_scope(|| {
                    if let Some((cached, end, entry)) = scout
                        .as_ref()
                        .filter(|s| s.image.is_some())
                        .and_then(|s| s.cached)
                    {
                        crate::elf::convert_source_instructions_slice(cached)
                            .map(|instructions| (instructions, Vec::new(), end, entry))
                    } else if scout.as_ref().is_some_and(|s| s.image.is_some()) {
                        crate::elf::decode_instructions_with_mode(
                            program.elf_bytes(),
                            &profile,
                            mode,
                        )
                        .map(|(instructions, end, entry)| (instructions, Vec::new(), end, entry))
                    } else {
                        crate::decode_with_mode(program.elf_bytes(), &profile, mode)
                    }
                })
                .map_err(TraceError::from)?;
        let image_limit = scout.as_ref().map_or(program_end_limit, |scout| {
            let stack_end = scout.device.memory_layout.stack_end;
            Some(program_end_limit.map_or(stack_end, |limit| limit.min(stack_end)))
        });
        if image_limit.is_some_and(|end| program_end > end) {
            return Err(
                TraceError::Backend("decoded ELF exceeds the configured program region").into(),
            );
        }
        let table_span = tracing::info_span!("continuation.block.pre.instruction_table").entered();
        let mut table = InstructionTable::new(&instructions)?;
        // An invalid plan is reported after the initial-image check.
        let fixture = memory_blocks.fixture;
        let ports = memory_call::port_plan(&table, &instructions, memory_blocks.ports);
        let plan = ports.map(|ports| table.port_calls = ports);
        drop(table_span);
        let ram = tracing::info_span!("continuation.block.pre.tracer_ram").entered();
        let cpu = if let Some(scout) = scout {
            let test_elf = RamWords::scout_image_has_tohost(program.elf_bytes(), program_end)?;
            let (entry, words) = if let Some(image) = scout.image {
                let words =
                    RamWords::from_admitted_image(&scout.device.memory_layout, image, test_elf)
                        .ok_or(TraceError::Backend("invalid scout RAM image"))?;
                (entry, words)
            } else {
                RamWords::load(program, &inputs.memory_config, &memory_init)?
            };
            SourceCpu::from_device(entry, words, scout.device, inputs.advice_tape)
        } else {
            let (entry, words) = RamWords::load(program, &inputs.memory_config, &memory_init)?;
            SourceCpu::from_image(entry, words, inputs)
        };
        drop(ram);
        let _span = tracing::info_span!("continuation.block.pre.compile_replay").entered();
        let decoded: Vec<_> = if instructions.len() >= 16_384 && rayon::current_num_threads() > 1 {
            instructions
                .into_par_iter()
                .map(|instruction| table.decode(instruction, fixture))
                .collect()
        } else {
            instructions
                .into_iter()
                .map(|instruction| table.decode(instruction, fixture))
                .collect()
        };
        let compiled = compile_replay_slice(&decoded);
        let execution = Self::from_cpu(
            Arc::new(SourceProgram {
                #[cfg(feature = "trace-timing")]
                measurements,
                instructions: decoded,
                compiled,
                table,
            }),
            cpu,
        );
        plan?;
        Ok(execution)
    }

    pub(crate) fn from_cpu(decoded: Arc<SourceProgram>, cpu: SourceCpu) -> Self {
        Self {
            program: decoded,
            cpu,
            dimensions: ExecutionDimensions::default(),
            #[cfg(test)]
            schedule_hook: None,
        }
    }

    pub(crate) fn rows(
        &mut self,
        capacity: usize,
        chunk_size: usize,
    ) -> Result<Vec<SourceTraceRow>, SourceExecutionError> {
        if rayon::current_num_threads() == 1 {
            let mut rows = Vec::with_capacity(capacity);
            let _ = self.program.run_steps(
                &mut self.cpu,
                &mut self.dimensions,
                RowSink::Vec(&mut rows),
                None,
            )?;
            Ok(rows)
        } else {
            self.run_parallel(capacity, chunk_size)
        }
    }

    pub(crate) fn into_output<T>(self, trace: T) -> TraceOutput<T> {
        let (advice_tape, memory, io_gap, device) = self.cpu.finish();
        let output = TraceOutput::with_dimensions(
            self.dimensions,
            trace,
            device,
            Some(final_memory_image(
                &io_gap,
                memory.materialized_nonzero_bytes(),
            )),
            Some(advice_tape.into_bytes()),
        );
        #[cfg(feature = "trace-timing")]
        timing::update(&self.program.measurements, |m| {
            m.source_call_done = Some(Instant::now());
        });
        output
    }

    #[cfg(test)]
    fn step(&mut self, rows: &mut Vec<SourceTraceRow>) -> Result<bool, SourceTraceError> {
        self.program.run_steps(
            &mut self.cpu,
            &mut self.dimensions,
            RowSink::Vec(rows),
            Some(1),
        )
    }
}

#[cfg(feature = "transpile-experimental")]
pub(crate) struct PrebuiltSource {
    instructions: Vec<DecodedInstruction>,
    compiled: Vec<ReplayInst>,
    table: InstructionTable,
    port_call_sites: Vec<(u64, u64)>,
    has_tohost: bool,
}

#[cfg(feature = "transpile-experimental")]
impl PrebuiltSource {
    pub(crate) fn port_call_sites(&self) -> &[(u64, u64)] {
        &self.port_call_sites
    }

    pub(crate) fn into_program(
        mut self,
        ports: &[(u64, MemoryCall)],
    ) -> Result<(Arc<SourceProgram>, bool), SourceExecutionError> {
        let mut origins = BTreeSet::new();
        for &(pc, call) in ports {
            let index = self
                .table
                .lookup(pc)
                .filter(|_| Stride::FULL.is_text_pc(pc))
                .ok_or(TraceError::Backend("port call origin is absent"))?;
            let decoded = &mut self.instructions[index as usize];
            let key = decoded.instruction.source_instruction().row().inline;
            if key.and_then(MemoryCall::from_key) != Some(call) || !origins.insert(pc) {
                return Err(
                    TraceError::Backend("port call origin differs from the call plan").into(),
                );
            }
            decoded.enable_port_call(call);
            self.compiled[index as usize] = ReplayInst::from_decoded(decoded);
        }
        self.table.port_calls = origins;
        let program = Arc::new(SourceProgram {
            #[cfg(feature = "trace-timing")]
            measurements: None,
            instructions: self.instructions,
            compiled: self.compiled.into(),
            table: self.table,
        });
        Ok((program, self.has_tohost))
    }
}

#[cfg(feature = "transpile-experimental")]
pub(crate) const PREBUILD_WORKER_PANIC: &str = "segment prebuild worker panicked";
#[cfg(feature = "transpile-experimental")]
pub(crate) const TOHOST_WORKER_PANIC: &str = "tohost scan panicked";

#[cfg(feature = "transpile-experimental")]
pub(crate) fn prebuild_panic_message(err: &SourceExecutionError) -> Option<&'static str> {
    if let SourceExecutionError::Trace(TraceError::Backend(msg)) = err {
        if *msg == PREBUILD_WORKER_PANIC || *msg == TOHOST_WORKER_PANIC {
            return Some(*msg);
        }
    }
    None
}

impl SourceProgram {
    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn prebuild_from_source(
        elf: &[u8],
        source_instructions: &[SourceInstruction],
        program_end: u64,
    ) -> Result<PrebuiltSource, SourceExecutionError> {
        let len = source_instructions.len();
        let mut base = u64::MAX;
        let mut highest = None::<u64>;
        let mut strictly_sorted = true;
        let mut prev_addr = None::<u64>;
        for inst in source_instructions {
            let addr = inst.row().address as u64;
            if !Stride::FULL.is_text_pc(addr) || prev_addr.is_some_and(|prev| addr <= prev) {
                strictly_sorted = false;
            }
            prev_addr = Some(addr);
            base = base.min(addr);
            highest = Some(highest.map_or(addr, |h| h.max(addr)));
        }
        let base = if highest.is_some() { base } else { 0 };
        let span = match highest {
            Some(highest) => highest
                .checked_add(INSTRUCTION_BYTES)
                .and_then(|end| end.checked_sub(base))
                .unwrap_or(u64::MAX),
            None => 0,
        };
        if span > InstructionTable::MAX_SPAN {
            return Err(SourceTraceError::ProgramTextTooLarge { span }.into());
        }
        let code_words = match highest {
            Some(highest) => {
                let start = usize::try_from(base / 8)
                    .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
                let end = highest
                    .checked_add(INSTRUCTION_BYTES)
                    .and_then(|end| usize::try_from(end.div_ceil(8)).ok())
                    .ok_or(SourceTraceError::ProgramTextTooLarge { span })?;
                start..end
            }
            None => code_region(std::iter::empty(), 0)
                .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?,
        };
        let mut slots = vec![InstructionTable::EMPTY; Stride::FULL.slots(span) as usize];
        let mut decoded = Vec::<DecodedInstruction>::with_capacity(len);
        let mut compiled = Vec::<ReplayInst>::with_capacity(len);
        let workers = if len >= 16_384 {
            available_parallelism().map_or(1, NonZeroUsize::get).min(8)
        } else {
            1
        };
        let chunk_len = len.div_ceil(workers.max(1)).max(1);
        let (has_tohost, worker_results) = scope(|s| {
            let tohost_handle = s.spawn(move || RamWords::scout_image_has_tohost(elf, program_end));
            let dec_spare = &mut decoded.spare_capacity_mut()[..len];
            let rep_spare = &mut compiled.spare_capacity_mut()[..len];
            let results = if strictly_sorted && len > 0 {
                let mut dec_rest = dec_spare;
                let mut rep_rest = rep_spare;
                let mut slot_rest = slots.as_mut_slice();
                let mut slot_origin = 0_usize;
                let mut handles = Vec::with_capacity(workers);
                let num_chunks = len.div_ceil(chunk_len);
                for (chunk_idx, src_chunk) in source_instructions.chunks(chunk_len).enumerate() {
                    let count = src_chunk.len();
                    let base_idx = chunk_idx * chunk_len;
                    let (dec_dst, next_dec) = dec_rest.split_at_mut(count);
                    let (rep_dst, next_rep) = rep_rest.split_at_mut(count);
                    dec_rest = next_dec;
                    rep_rest = next_rep;
                    let slot_end = if chunk_idx + 1 == num_chunks {
                        slot_origin + slot_rest.len()
                    } else {
                        let next_addr = source_instructions[base_idx + count].row().address as u64;
                        Stride::FULL.slots(next_addr - base) as usize
                    };
                    let (slot_dst, next_slots) = slot_rest.split_at_mut(slot_end - slot_origin);
                    let my_slot_origin = slot_origin;
                    slot_rest = next_slots;
                    slot_origin = slot_end;
                    handles.push(s.spawn(move || {
                        let mut sites = Vec::new();
                        for (offset, &source) in src_chunk.iter().enumerate() {
                            let inst = match Instruction::try_from_source_instruction(source) {
                                Ok(inst) => inst,
                                Err(err) => {
                                    return (
                                        offset,
                                        Err(SourceExecutionError::Trace(TraceError::Program(
                                            ProgramError::MalformedImage(err),
                                        ))),
                                    );
                                }
                            };
                            let addr = inst.address();
                            let Ok(slot) = u32::try_from(Stride::FULL.slots(addr - base)) else {
                                return (
                                    offset,
                                    Err(SourceTraceError::ProgramTextTooLarge { span }.into()),
                                );
                            };
                            let Ok(index) = u32::try_from(base_idx + offset) else {
                                return (
                                    offset,
                                    Err(SourceTraceError::ProgramTextTooLarge { span }.into()),
                                );
                            };
                            slot_dst[slot as usize - my_slot_origin] = index;
                            if let Some(call) = source.row().inline.and_then(PortCall::from_key) {
                                sites.push((addr, u64::from(call.advice_code())));
                            }
                            let dec = DecodedInstruction::new(inst, false);
                            let rep = ReplayInst::from_decoded(&dec);
                            let _ = dec_dst[offset].write(dec);
                            let _ = rep_dst[offset].write(rep);
                        }
                        (count, Ok(sites))
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for handle in handles {
                    out.push(handle.join().unwrap_or_else(|payload| {
                        crate::dispose_panic_payload(payload);
                        crate::record_worker_panic(PREBUILD_WORKER_PANIC);
                        (0, Err(TraceError::Backend(PREBUILD_WORKER_PANIC).into()))
                    }));
                }
                out
            } else {
                let mut dec_rest = dec_spare;
                let mut rep_rest = rep_spare;
                let mut handles = Vec::with_capacity(workers);
                for src_chunk in source_instructions.chunks(chunk_len) {
                    let count = src_chunk.len();
                    let (dec_dst, next_dec) = dec_rest.split_at_mut(count);
                    let (rep_dst, next_rep) = rep_rest.split_at_mut(count);
                    dec_rest = next_dec;
                    rep_rest = next_rep;
                    handles.push(s.spawn(move || {
                        let mut sites = Vec::new();
                        for (offset, &source) in src_chunk.iter().enumerate() {
                            let inst = match Instruction::try_from_source_instruction(source) {
                                Ok(inst) => inst,
                                Err(err) => {
                                    return (
                                        offset,
                                        Err(SourceExecutionError::Trace(TraceError::Program(
                                            ProgramError::MalformedImage(err),
                                        ))),
                                    );
                                }
                            };
                            if let Some(call) = source.row().inline.and_then(PortCall::from_key) {
                                sites.push((inst.address(), u64::from(call.advice_code())));
                            }
                            let dec = DecodedInstruction::new(inst, false);
                            let rep = ReplayInst::from_decoded(&dec);
                            let _ = dec_dst[offset].write(dec);
                            let _ = rep_dst[offset].write(rep);
                        }
                        (count, Ok(sites))
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for handle in handles {
                    out.push(handle.join().unwrap_or_else(|payload| {
                        crate::dispose_panic_payload(payload);
                        crate::record_worker_panic(PREBUILD_WORKER_PANIC);
                        (0, Err(TraceError::Backend(PREBUILD_WORKER_PANIC).into()))
                    }));
                }
                out
            };
            let tohost = tohost_handle.join().unwrap_or_else(|payload| {
                crate::dispose_panic_payload(payload);
                crate::record_worker_panic(TOHOST_WORKER_PANIC);
                Err(TraceError::Backend(TOHOST_WORKER_PANIC).into())
            });
            (tohost, results)
        });
        let mut first_err: Option<SourceExecutionError> = None;
        let mut panic_err: Option<SourceExecutionError> = None;
        let mut total_sites = 0_usize;
        for (_, res) in &worker_results {
            if let Ok(sites) = res {
                total_sites += sites.len();
            }
        }
        let all_ok = worker_results.iter().all(|(_, res)| res.is_ok());
        if !all_ok {
            let mut cursor = 0_usize;
            let dec_spare = &mut decoded.spare_capacity_mut()[..len];
            for (chunk_idx, (init_count, res)) in worker_results.into_iter().enumerate() {
                let slice_len = source_instructions
                    .chunks(chunk_len)
                    .nth(chunk_idx)
                    .map_or(0, <[SourceInstruction]>::len);
                for slot in &mut dec_spare[cursor..cursor + init_count] {
                    // SAFETY: the worker initialized `0..init_count` in this chunk.
                    unsafe { slot.assume_init_drop() };
                }
                cursor += slice_len;
                if let Err(err) = res {
                    if panic_err.is_none() && prebuild_panic_message(&err).is_some() {
                        panic_err = Some(err);
                    } else if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
            if panic_err.is_none() {
                panic_err = has_tohost
                    .err()
                    .filter(|err| prebuild_panic_message(err).is_some());
            }
            return Err(panic_err
                .or(first_err)
                .unwrap_or_else(|| TraceError::Backend("segment prebuild failed").into()));
        }
        // SAFETY: every chunk returned Ok after initializing all `chunk.len()` entries,
        // covering `0..len` contiguously without gaps.
        unsafe {
            decoded.set_len(len);
            compiled.set_len(len);
        }
        let has_tohost = has_tohost?;
        if !strictly_sorted {
            for (index, inst) in decoded.iter().enumerate() {
                let slot = u32::try_from(Stride::FULL.slots(inst.instruction.address() - base))
                    .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
                let index = u32::try_from(index)
                    .map_err(|_| SourceTraceError::ProgramTextTooLarge { span })?;
                slots[slot as usize] = index;
            }
        }
        let mut port_call_sites = Vec::with_capacity(total_sites);
        for (_, res) in worker_results {
            if let Ok(sites) = res {
                port_call_sites.extend(sites);
            }
        }
        Ok(PrebuiltSource {
            instructions: decoded,
            compiled,
            table: InstructionTable {
                base,
                slots,
                code_words,
                port_calls: BTreeSet::new(),
            },
            port_call_sites,
            has_tohost,
        })
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn from_decoded(
        instructions: Vec<DecodedInstruction>,
        table: InstructionTable,
    ) -> Self {
        let compiled = compile_replay_slice(&instructions);
        Self {
            #[cfg(feature = "trace-timing")]
            measurements: None,
            instructions,
            compiled,
            table,
        }
    }

    #[expect(clippy::expect_used)]
    pub(crate) fn run_steps(
        &self,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        rows: RowSink<'_>,
        remaining: Option<usize>,
    ) -> Result<bool, SourceTraceError> {
        #[cfg(feature = "trace-timing")]
        let (before, recorded) = (
            dimensions.trace_length,
            match &rows {
                RowSink::DiscardDirty(_) => false,
                #[cfg(feature = "transpile-experimental")]
                RowSink::Discard => false,
                _ => true,
            },
        );
        let result = match rows {
            RowSink::Vec(rows) => self.run_steps_inner::<true>(
                cpu,
                dimensions,
                |row, _| rows.push(row),
                None,
                remaining,
                |_| {},
            ),
            RowSink::WithSecondWords {
                rows,
                second_words,
                calls,
            } => self.run_steps_inner::<true>(
                cpu,
                dimensions,
                |row, second| {
                    rows.push(row);
                    second_words.extend(second);
                },
                Some(calls),
                remaining,
                |_| {},
            ),
            RowSink::Window(mut window) => self.run_steps_inner::<true>(
                cpu,
                dimensions,
                |row, _| {
                    let (slot, rest) = std::mem::take(&mut window)
                        .split_first_mut()
                        .expect("source row window covers the row budget");
                    window = rest;
                    let _ = slot.write(row);
                },
                None,
                remaining,
                |_| {},
            ),
            RowSink::DiscardDirty(dirty) => self.run_steps_mode::<false, ScheduleMemory<'_>>(
                cpu,
                dimensions,
                |_, _| {},
                None,
                remaining,
                |_| {},
                &mut ScheduleMemory(dirty),
                &mut port_scratch(0),
            ),
            #[cfg(feature = "transpile-experimental")]
            RowSink::Discard => {
                self.run_steps_inner::<false>(cpu, dimensions, |_, _| {}, None, remaining, |_| {})
            }
        };
        #[cfg(feature = "trace-timing")]
        timing::update(&self.measurements, |m| {
            let count = (dimensions.trace_length - before) as u64;
            m.instruction_visits += count;
            if recorded {
                m.rows_emitted += count;
                m.source_row_bytes_produced += count * std::mem::size_of::<SourceTraceRow>() as u64;
            }
        });
        result
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared live step loop covers serial, scout, and schedule modes"
    )]
    fn step_mode<const RECORD: bool, M: StepObserver>(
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
        segment::replay::run_live_mode::<RECORD, M>(
            self, cpu, dimensions, record, calls, remaining, observe, memory, scratch,
        )
    }
}

#[cfg(feature = "transpile-experimental")]
pub(crate) fn latch_halt(cpu: &mut SourceCpu, kind: Kind) -> bool {
    Live.halt(cpu, kind)
}

#[cfg(test)]
mod port_tests;
#[cfg(test)]
#[expect(unused_results, clippy::assert_is_empty, clippy::unreadable_literal)]
mod tests;
