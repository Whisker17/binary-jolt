use binary_jolt_isa::{PortCall, PortWords, SourceTraceError};
use jolt_riscv::{RamAccess, RamWrite};

pub(in crate::source_trace) trait StepMemory {
    type Error: From<SourceTraceError>;
    const ALIGN_STOP: bool = false;

    fn port(
        &mut self,
        _cycle: u64,
        _call: PortCall,
        _ports: &[PortWords],
        _writer: usize,
        _post: &[u64],
    ) {
    }

    fn row(&mut self, _index: u32, _access: RamAccess, _second: Option<(RamWrite, usize)>) {}
}

pub(in crate::source_trace) struct Live;

impl StepMemory for Live {
    type Error = SourceTraceError;
}
