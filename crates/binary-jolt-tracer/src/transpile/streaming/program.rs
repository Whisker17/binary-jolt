use crate::AsDeclaredProgram;
use binary_jolt_isa::{Profile, INSTRUCTION_BYTES};

use super::{
    BinaryJoltProgram, DecodeMode, JoltProgram, RunTimings, TraceInputs, TraceLogConfig,
    TraceLogObserver, TraceLogSummary, TraceLogWindow, TraceOutput, TranspileError,
    TranspiledProgram,
};

/// A producer and program whose full profile and ELF identities match.
pub struct BoundTraceLog<'a> {
    producer: &'a TranspiledProgram,
    program: &'a JoltProgram,
}

impl BoundTraceLog<'_> {
    pub const fn profile(&self) -> Profile {
        self.producer.profile()
    }

    /// Streams the trace log after identity checks. The observer runs on both
    /// producer and consumer threads and must not block either.
    pub fn run(
        &self,
        inputs: TraceInputs,
        config: TraceLogConfig,
        slots: [&mut [u8]; 2],
        consume: impl FnMut(TraceLogWindow<'_>) -> Result<(), TranspileError>,
        observer: Option<&TraceLogObserver<'_>>,
    ) -> Result<(TraceOutput<TraceLogSummary>, RunTimings), TranspileError> {
        self.producer
            .timed_trace_log_inner(self.program, inputs, config, slots, consume, observer)
    }
}

impl TranspiledProgram {
    /// Checks both identities before the CUDA ingress acquires its trace-log slots.
    pub fn bind_trace_log<'a>(
        &'a self,
        program: &'a dyn AsDeclaredProgram,
    ) -> Result<BoundTraceLog<'a>, TranspileError> {
        let program = program.as_declared_program().check_profile(self.profile)?;
        self.check_elf_identity(program)?;
        Ok(BoundTraceLog {
            producer: self,
            program,
        })
    }

    /// Streams the same trace log with opt-in blocking and execution intervals.
    /// The observer runs on both producer and consumer threads and must not block either.
    pub fn timed_trace_log_observed(
        &self,
        program: &dyn AsDeclaredProgram,
        inputs: TraceInputs,
        config: TraceLogConfig,
        slots: [&mut [u8]; 2],
        consume: impl FnMut(TraceLogWindow<'_>) -> Result<(), TranspileError>,
        observer: Option<&TraceLogObserver<'_>>,
    ) -> Result<(TraceOutput<TraceLogSummary>, RunTimings), TranspileError> {
        self.bind_trace_log(program)?
            .run(inputs, config, slots, consume, observer)
    }

    /// Compact immutable program bytes for the paired device trace decoder. Text must be
    /// contiguous strict RV64IM; the native producer remains bound to this ELF.
    pub fn compact_trace_program(
        &self,
        program: &BinaryJoltProgram,
    ) -> Result<(Vec<u32>, u64), TranspileError> {
        if self.library.trace_log.is_none() {
            return Err(TranspileError::TraceLog("execution-only translation"));
        }
        if self.mode != DecodeMode::Strict {
            return Err(TranspileError::Identity);
        }
        self.check_program_identity(program)?;
        let instructions = &self.program.instructions;
        let first = instructions
            .first()
            .ok_or(TranspileError::TraceLog("empty program"))?
            .instruction
            .address();
        let bytes = instructions
            .len()
            .checked_mul(INSTRUCTION_BYTES as usize)
            .filter(|_| instructions.len() <= 1 << TraceLogConfig::MAX_LOG_BYTECODE)
            .ok_or(TranspileError::TraceLog(
                "program exceeds native bytecode capacity",
            ))?;
        if first.checked_add(bytes as u64).is_none() {
            return Err(TranspileError::TraceLog("text wraps"));
        }
        for (index, instruction) in instructions.iter().enumerate() {
            if instruction.instruction.address() != first + index as u64 * INSTRUCTION_BYTES
                || instruction
                    .instruction
                    .source_instruction()
                    .row()
                    .is_compressed
            {
                return Err(TranspileError::TraceLog(
                    "DeviceTrace requires contiguous four-byte text",
                ));
            }
        }
        let mut raw = vec![0_u32; instructions.len()];
        for &(address, byte) in &self.memory_init {
            if let Some(offset) = address
                .checked_sub(first)
                .filter(|&offset| offset < bytes as u64)
            {
                let offset = offset as usize;
                let slot_bytes = INSTRUCTION_BYTES as usize;
                raw[offset / slot_bytes] |= u32::from(byte) << (8 * (offset % slot_bytes));
            }
        }
        Ok((raw, first))
    }
}
