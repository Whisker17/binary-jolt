use std::{
    ffi::{c_int, c_void},
    mem::size_of,
};

use binary_jolt_isa::DecodeMode;
use common::protected_words::ProtectedWords;

use crate::BinaryJoltProgram;

use super::super::{
    CaptureAbi, CaptureBuild, Context, NativeMemory, NativeOutput, NativeStop, NativeStraddle,
    Optimization, PrebuiltBinary, TranspileError, TranspiledProgram,
};
use super::{NativeBaseLog, NativeBasePlan};
use crate::source_trace::SourceExecution;

#[repr(C)]
struct NativeBaseMemory {
    straddle: NativeStraddle,
    ram: *mut u64,
}

const _: () = assert!(size_of::<NativeBaseMemory>() == 56);

pub(in crate::transpile) unsafe extern "C" fn memory_base(
    context: *mut c_void,
    index: u32,
    base: u64,
    value: u64,
    output: *mut NativeMemory,
) -> c_int {
    // SAFETY: the compact base translation passes its live context.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    // SAFETY: the compact base translation passes its local 56-byte Mem,
    // which matches NativeBaseMemory.
    let output = unsafe { &mut *output.cast::<NativeBaseMemory>() };
    context.callback(|context| {
        if let Some(second) = context.access(index, base, value, &mut output.straddle.memory)? {
            output.straddle.second_pre = second.pre_value;
            output.straddle.second_post = second.post_value;
            context.dimensions.ram_bounds.observe(second.address);
        }
        output.ram = context.cpu.ram.data.native_flat_parts_tracked().0;
        Ok(())
    })
}

impl TranspiledProgram {
    pub(super) fn prepare_base_packet_kernel(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: NativeBasePlan<'_>,
        protected_words: Option<ProtectedWords>,
        binary: Option<&[u8]>,
        retain_binary: bool,
        hot_regions: &[u64],
    ) -> Result<Self, TranspileError> {
        Self::prepare_execution(
            program,
            mode,
            plan,
            protected_words,
            binary.map(PrebuiltBinary::Bytes),
            Some(CaptureBuild {
                abi: CaptureAbi::Base(plan),
                optimization: Optimization::O0,
                retain_binary,
                hot_regions,
                native_tuning: true,
                persist_to: None,
            }),
        )
    }

    pub(super) fn run_base_log(
        &self,
        execution: &mut SourceExecution,
        log: &mut NativeBaseLog,
        budget: usize,
    ) -> Result<NativeStop, TranspileError> {
        self.run_native(
            &execution.program,
            &mut execution.cpu,
            &mut execution.dimensions,
            NativeOutput::Base(log),
            budget,
        )
    }
}
