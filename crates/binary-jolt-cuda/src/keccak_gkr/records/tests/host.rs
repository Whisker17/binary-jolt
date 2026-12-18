use super::{Binding, Chain, KeccakGkrError, Phase, Records, Stage, BAD};

// SAFETY: synchronous host calls borrow the repr(C) binding and records only for the call.
unsafe extern "C" {
    pub(super) fn bjk_host_records(binding: *const Binding, records: *const Records, op: u32);
    fn bjk_host_resident(binding: *const Binding);
}

impl Chain<'_> {
    /// # Safety
    /// Use only synchronous host-reference allocations. Each host ranked
    /// pointer refers to a slice of Ranked with the declared length.
    pub unsafe fn project_host(&mut self) -> Result<Records, KeccakGkrError> {
        // SAFETY: the caller supplies all host fixture buffers for this invocation.
        unsafe { self.launch(0, false) }?;
        Ok(self.records)
    }

    /// # Safety
    /// Use the same owned host allocations as project_host, with an
    /// initialized duplex. No host method participates in CUDA dispatch.
    pub unsafe fn native_host(&mut self) -> Result<(), KeccakGkrError> {
        if self.native.has_ticks() {
            return Err(BAD);
        }
        // SAFETY: all host allocations remain owned by the fixture.
        unsafe { self.launch(0, true) }?;
        // SAFETY: host cursor is initialized by the completed projection and low draw.
        if unsafe { *(self.status() as *const u32) } != 0 {
            self.stage = Stage::Failed;
            return Err(BAD);
        }
        // SAFETY: the caller owns a complete seeded witness and live duplex.
        unsafe { bjk_host_resident(&raw const self.native.binding) };
        self.native.phase = Phase::Finished;
        Ok(())
    }
}
