use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;

impl Context<'_> {
    // A nonzero status makes generated C return immediately. The driver
    // reports the error and discards the failed execution.
    pub(super) fn callback(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<(), TranspileError>,
    ) -> c_int {
        let result = catch_unwind(AssertUnwindSafe(|| run(self)));
        match result.unwrap_or(Err(TranspileError::CallbackPanicked)) {
            Ok(()) => 0,
            Err(error) => {
                self.error = Some(error);
                1
            }
        }
    }
}

impl TranspiledProgram {
    pub(super) fn run_cpu(
        &self,
        program: &SourceProgram,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        window: Option<&mut [MaybeUninit<SourceTraceRow>]>,
        budget: usize,
    ) -> Result<NativeStop, TranspileError> {
        self.run_native(
            program,
            cpu,
            dimensions,
            window.map_or(NativeOutput::Discard, NativeOutput::Rows),
            budget,
        )
    }

    pub(super) fn run_native(
        &self,
        program: &SourceProgram,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        mut output: NativeOutput<'_>,
        budget: usize,
    ) -> Result<NativeStop, TranspileError> {
        let mut state = NativeState {
            x: std::array::from_fn(|index| cpu.x[index] as u64),
            pc: cpu.read_pc(),
            count: 0,
        };
        let mut context = Context {
            program,
            cpu,
            dimensions,
            error: None,
        };
        let (entry, destination) = match &mut output {
            NativeOutput::Rows(window) => {
                if window.len() < budget {
                    return Err(TranspileError::Buffer {
                        capacity: window.len(),
                        required: budget,
                    });
                }
                (
                    self.library
                        .emit
                        .ok_or(TranspileError::TraceLog("execution-only translation"))?,
                    window.as_mut_ptr().cast(),
                )
            }
            NativeOutput::Node(log) => {
                log.loan_ram(context.cpu);
                (self.library.execute, std::ptr::from_mut(*log).cast())
            }
            NativeOutput::Base(log) | NativeOutput::Segment(log, _) => {
                log.common.loan_ram(context.cpu);
                log.loan_advice(context.cpu);
                (self.library.execute, std::ptr::from_mut(*log).cast())
            }
            NativeOutput::Discard => (self.library.execute, std::ptr::null_mut()),
        };
        // SAFETY: state/context live for the synchronous call, and generated code
        // writes at most budget entries into the unique caller-provided window.
        // The compact entries supply the log ABI selected by their translation.
        let status = unsafe {
            entry(
                &raw mut state,
                budget as u64,
                destination,
                (&raw mut context).cast(),
                self.library.memory,
            )
        };
        if matches!(context.error, Some(TranspileError::CallbackPanicked)) {
            return Err(TranspileError::CallbackPanicked);
        }
        for (destination, value) in context.cpu.x.iter_mut().zip(state.x) {
            *destination = value as i64;
        }
        context.cpu.update_pc(state.pc);
        let source_rows = state.count as usize;
        context.cpu.trace_len += source_rows;
        context.dimensions.trace_length += source_rows;
        if let Some(error) = context.error {
            return Err(error);
        }
        match status {
            1 => Ok(NativeStop::Budget),
            4 => Ok(NativeStop::Call),
            2 => Err(SourceTraceError::PcOutsideProgram { pc: state.pc }.into()),
            6 => Err(SourceTraceError::EndedWithoutHalt { pc: state.pc }.into()),
            _ => {
                let index = program
                    .instructions
                    .iter()
                    .position(|instruction| instruction.instruction.address() == state.pc)
                    .ok_or(SourceTraceError::PcOutsideProgram { pc: state.pc })?;
                let kind = program.instructions[index].kind;
                if status == 0
                    && match output {
                        NativeOutput::Segment(_, terminal) => {
                            TerminalEffect::latch(context.cpu, kind, |effect, before| {
                                *terminal = Some((effect, before));
                            })
                        }
                        _ => latch_halt(context.cpu, kind),
                    }
                {
                    return Ok(NativeStop::Finished);
                }
                Err(SourceTraceError::UnsupportedInstruction { pc: state.pc, kind }.into())
            }
        }
    }
}
