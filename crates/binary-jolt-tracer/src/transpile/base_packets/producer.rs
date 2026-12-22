use std::{
    sync::{mpsc::sync_channel, Arc},
    thread::{self, Builder},
};

use binary_jolt_isa::DecodeMode;
use common::protected_words::ProtectedWords;
use jolt_program::execution::{TraceInputs, TraceOutput};

use crate::{source_trace::SourceProgram, BinaryJoltProgram};

use super::super::{TranspileError, TranspiledProgram};
use super::{execution::NativeBaseExecution, NativeBasePacket, NativeBasePlan};

/// Native execution tied to the bytecode used for continuation proving.
pub struct NativeBaseProgram<'a> {
    pub(super) native: TranspiledProgram,
    pub(super) plan: NativeBasePlan<'a>,
    pub(super) identity: Arc<()>,
}

impl<'a> NativeBaseProgram<'a> {
    pub(in crate::transpile) fn source(&self) -> &SourceProgram {
        &self.native.program
    }

    pub fn compile(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
    ) -> Result<Self, TranspileError> {
        let plan = bytecode.into();
        let native = TranspiledProgram::prepare_base_packet_kernel(
            program,
            mode,
            plan,
            protected_words,
            None,
            false,
            &[],
        )?;
        Ok(Self::new(native, plan))
    }

    pub(super) fn new(native: TranspiledProgram, plan: NativeBasePlan<'a>) -> Self {
        Self {
            native,
            plan,
            identity: Arc::new(()),
        }
    }

    /// Delivers packets to a cut and transport consumer while capture runs.
    /// The queue holds at most two packets. An error invalidates the execution
    /// and any cuts already emitted by the consumer.
    pub fn capture_pipelined(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        window_source_rows: usize,
        max_source_rows: usize,
        emit: impl FnMut(NativeBasePacket) -> Result<(), TranspileError> + Send,
    ) -> Result<TraceOutput<()>, TranspileError> {
        thread::scope(|scope| {
            let (send, recv) = sync_channel(2);
            let worker = Builder::new()
                .name("native-base-consumer".into())
                .spawn_scoped(scope, move || recv.into_iter().try_for_each(emit))?;
            let output = self.capture(
                program,
                inputs,
                window_source_rows,
                max_source_rows,
                move |packet| send.send(packet).map_err(|_| TranspileError::Consumer),
            );
            worker.join().map_err(|_| TranspileError::Consumer)??;
            output
        })
    }

    /// Streams source-row windows in program order. Memory calls and GF128
    /// pairs fit within a single window. The caller admits proof cuts separately
    /// and accepts the streamed prefix only on successful execution.
    pub fn capture(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        window_source_rows: usize,
        max_source_rows: usize,
        mut emit: impl FnMut(NativeBasePacket) -> Result<(), TranspileError>,
    ) -> Result<TraceOutput<()>, TranspileError> {
        if window_source_rows == 0 {
            return Err(TranspileError::TraceLog("invalid native base window bound"));
        }
        let mut execution = self.start_capture(program, inputs, max_source_rows)?;
        while let Some(packet) = execution.next_packet(window_source_rows)? {
            emit(packet)?;
        }
        execution.finish()
    }

    /// Starts a native execution that can pause and resume on the same RAM image.
    pub fn start_capture(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        max_source_rows: usize,
    ) -> Result<NativeBaseExecution<'_, 'a>, TranspileError> {
        NativeBaseExecution::new(
            self,
            self.native.initialize(program, inputs)?,
            max_source_rows,
        )
    }

    /// Starts from the program and memory configuration bound by `preload`.
    pub fn start_preloaded(
        &self,
        inputs: TraceInputs,
        max_source_rows: usize,
    ) -> Result<NativeBaseExecution<'_, 'a>, TranspileError> {
        NativeBaseExecution::new(
            self,
            self.native.initialize_preloaded(inputs)?,
            max_source_rows,
        )
    }
}
