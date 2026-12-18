//! The session owns the allocations and stream. One graph executable is valid
//! for one lease generation.
use super::lease::Ticket;
use super::{AllocationSet, Binding, BoundPlan, KeccakGkrError, Phase, ResidentPlan, INVALID};
use crate::keccak_gkr::records::History;
use std::ffi::c_void;
use std::ptr;

// SAFETY: graph.cuh exports this C ABI. The binding is repr(C), handles
// are opaque and each mutable buffer has an explicit or fixed length.
unsafe extern "C" {
    fn bjk_cuda_synchronize(stream: u64) -> i32;
    fn bjk_capture(
        stream: u64,
        binding: *const Binding,
        fixture: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn bjk_record_phase(stream: u64, binding: *const Binding, part: u32, layer: u32) -> i32;
    fn bjk_pending() -> i32;
    pub(in crate::keccak_gkr) fn bjk_graph_submit(stream: u64, graph: *mut c_void) -> i32;
    pub(in crate::keccak_gkr) fn bjk_graph_destroy(graph: *mut c_void);
    #[cfg(test)]
    pub(in crate::keccak_gkr) fn bjk_graph_drain(
        stream: u64,
        graph: *mut c_void,
        out: *mut u8,
        size: u64,
    ) -> i32;
    #[cfg(test)]
    fn bjk_graph_times(graph: *mut c_void, ns: *mut u64) -> i32;
}

pub(in crate::keccak_gkr) fn check(
    operation: &'static str,
    status: i32,
) -> Result<(), KeccakGkrError> {
    if status == 0 {
        Ok(())
    } else {
        Err(KeccakGkrError::Driver { operation, status })
    }
}

pub struct Graph {
    raw: *mut c_void,
    lease: Submission,
}

/// Submission right for a single standalone or enclosing joint executable.
pub struct Submission {
    stream: u64,
    ticket: Ticket,
}

impl AllocationSet {
    /// Drain the failed stream before restoring all in-place state, and wait
    /// for the reset to finish before accepting the new generation.
    ///
    /// # Safety
    /// The stream and allocations must still be live on the current device.
    /// On success the callback must have restored the complete seed, duplex,
    /// claims and command image using that stream.
    pub unsafe fn recover(
        &self,
        next: u64,
        initialize: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.recover_after(
            next,
            |stream| {
                // SAFETY: the failed capture recorded this live stream on the current device.
                let status = unsafe { bjk_cuda_synchronize(stream) };
                check("resident recovery fence", status)
            },
            initialize,
        )
    }
}

impl BoundPlan<'_> {
    /// Record one native phase in the joint driver's capture.
    ///
    /// # Safety
    /// The caller holds the capture and exclusive leases through the last
    /// execution. Initialize the constants, sliced witness, duplex, instance,
    /// output and any shared driver for this plan before first use.
    pub unsafe fn record_next(
        &mut self,
        stream: u64,
        generation: u64,
    ) -> Result<(), KeccakGkrError> {
        self.allocation.check(generation)?;
        let (part, layer) = match self.phase {
            Phase::Head => (0, 0),
            Phase::Prologue(i) => (1, i),
            Phase::Rounds(i) => (2, i),
            Phase::Terminals(i) => (3, i),
            Phase::Beta(i) => (4, i),
            Phase::Tail => (5, 0),
            Phase::Finished | Phase::Failed => return Err(INVALID),
        };
        if stream == 0 || generation != self.generation || self.stream.is_some_and(|s| s != stream)
        {
            return Err(INVALID);
        }
        // SAFETY: the caller owns the capture and leases. CUDA copies the binding.
        let code = unsafe { bjk_record_phase(stream, &raw const self.binding, part, layer) };
        if let Err(error) = check("resident capture phase", code) {
            self.phase = Phase::Failed;
            return Err(error);
        }
        self.stream = Some(stream);
        self.advance()
    }

    /// Capture a standalone executable without executing the proof.
    ///
    /// # Safety
    /// The caller supplies a live nonblocking stream and device regions of
    /// the declared sizes on the current device.
    pub unsafe fn capture(self, stream: u64) -> Result<Graph, KeccakGkrError> {
        if stream == 0 || self.phase != Phase::Head || self.binding.ticked != 0 {
            return Err(INVALID);
        }
        self.capture_graph(stream, false)
    }

    pub(super) fn capture_graph(self, stream: u64, fixture: bool) -> Result<Graph, KeccakGkrError> {
        self.allocation.check(self.generation)?;
        let mut raw = ptr::null_mut();
        // SAFETY: only called with a checked session or fixture binding.
        // CUDA copies the arguments and returns a unique executable.
        check("resident graph capture", unsafe {
            bjk_capture(
                stream,
                &raw const self.binding,
                u32::from(fixture),
                &raw mut raw,
            )
        })?;
        Graph::attach(raw, self.registration(stream))
    }

    /// Register the enclosing driver's executable after successful instantiation.
    /// It must submit and complete through this handle for every replay.
    pub fn finish_recording(self) -> Result<Submission, KeccakGkrError> {
        if self.phase != Phase::Finished {
            return Err(INVALID);
        }
        self.registration(self.stream.ok_or(INVALID)?)
    }

    fn registration(&self, stream: u64) -> Result<Submission, KeccakGkrError> {
        let ticket = self
            .allocation
            .captured(self.generation, self.key, stream)?;
        Ok(Submission { stream, ticket })
    }

    #[cfg(test)]
    /// # Safety
    /// Transfer sole ownership of the joint fixture's executable, captured
    /// with this completed cursor on its recorded stream.
    pub(in crate::keccak_gkr) unsafe fn adopt_graph(
        self,
        raw: *mut c_void,
    ) -> Result<Graph, KeccakGkrError> {
        Graph::attach(raw, self.finish_recording())
    }
}

impl Submission {
    pub(in crate::keccak_gkr) fn belongs_to(&self, allocation: &AllocationSet) -> bool {
        self.ticket.belongs_to(allocation)
    }

    pub(in crate::keccak_gkr) fn submit_records(
        &mut self,
        generation: u64,
        plan: &ResidentPlan,
        history: History,
        launch: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.dispatch(generation, plan, Some(history), launch)
    }

    /// Pass the enclosing launch here so all graph variants share the same
    /// pending-error check, geometry guard and exclusive flight.
    pub fn submit(
        &mut self,
        generation: u64,
        plan: &ResidentPlan,
        launch: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.dispatch(generation, plan, None, launch)
    }

    fn dispatch(
        &mut self,
        generation: u64,
        plan: &ResidentPlan,
        history: Option<History>,
        launch: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.ticket.submit(
            generation,
            plan,
            || {
                // SAFETY: this only reads and clears the calling thread's CUDA error state.
                let status = unsafe { bjk_pending() };
                check("pending CUDA error", status)
            },
            || {
                // Retain through recovery even if launch partially succeeds
                // and the submission handle is dropped before the fence.
                if let Some(history) = history {
                    self.ticket.retain(history);
                }
                launch(self.stream)
            },
        )
    }

    /// Report the actual enclosing fence result and device status after drain.
    pub fn complete(
        &mut self,
        generation: u64,
        completion: Result<u32, KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.ticket.finish(generation, completion)
    }
}

impl Graph {
    fn attach(
        raw: *mut c_void,
        registration: Result<Submission, KeccakGkrError>,
    ) -> Result<Self, KeccakGkrError> {
        if raw.is_null() {
            return Err(INVALID);
        }
        let lease = registration.inspect_err(|_| {
            // SAFETY: capture returned a unique graph which has never been submitted.
            unsafe { bjk_graph_destroy(raw) };
        })?;
        Ok(Self { raw, lease })
    }

    /// Submit once, without a host fence.
    ///
    /// # Safety
    /// The caller preserves exclusive initialized storage at every captured
    /// address, including the session duplex, through the proof-wide drain.
    /// The current device and stream must match capture.
    pub unsafe fn submit(
        &mut self,
        generation: u64,
        plan: &ResidentPlan,
    ) -> Result<(), KeccakGkrError> {
        self.lease.submit(generation, plan, |stream| {
            // SAFETY: the caller retains all allocations through the drain.
            // This ticket has exclusive access on the capture stream.
            let status = unsafe { bjk_graph_submit(stream, self.raw) };
            check("resident graph launch", status)
        })
    }

    /// A successful fence and device status restore the graph for reuse.
    pub fn complete(
        &mut self,
        generation: u64,
        completion: Result<u32, KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        self.lease.complete(generation, completion)
    }

    #[cfg(test)]
    pub(in crate::keccak_gkr) fn drain(
        &mut self,
        generation: u64,
        out: &mut [u8],
    ) -> Result<(), KeccakGkrError> {
        if out.len() < 4 || !self.lease.ticket.owns_flight(generation) {
            return Err(INVALID);
        }
        // SAFETY: the graph checks the complete length before copying into out.
        let result = check("resident proof drain", unsafe {
            bjk_graph_drain(
                self.lease.stream,
                self.raw,
                out.as_mut_ptr(),
                out.len() as u64,
            )
        });
        self.complete(
            generation,
            result.and_then(|()| {
                out[..4]
                    .try_into()
                    .map(u32::from_le_bytes)
                    .map_err(|_| INVALID)
            }),
        )
    }

    #[cfg(test)]
    pub(super) fn times(&self) -> Result<[u64; 130], KeccakGkrError> {
        let mut times = [0; 130];
        // SAFETY: the graph owns all marks and the output spans all boundaries.
        check("resident graph timers", unsafe {
            bjk_graph_times(self.raw, times.as_mut_ptr())
        })?;
        Ok(times)
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: capture returned a unique executable, destroyed exactly once.
        unsafe { bjk_graph_destroy(self.raw) };
    }
}
