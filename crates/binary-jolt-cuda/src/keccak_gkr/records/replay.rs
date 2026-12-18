//! A capture fixes capacities and addresses. Each launch binds fresh proof
//! identity, count prefixes, replay leases and the device invocation image.
#[cfg(feature = "cuda")]
use super::{
    links::{Hosted, Recording},
    Progress, Routed, Writer, PROGRESS_OFFSET,
};
use super::{Chain, Declaration, KeccakGkrError, Records, Stage, BAD};
#[cfg(feature = "cuda")]
use crate::keccak_gkr::early::Batch;
#[cfg(feature = "cuda")]
use crate::keccak_gkr::resident::graph::Submission as NativeSubmission;
use binary_jolt_verifier::HashSuite;

#[derive(PartialEq, Eq)]
pub(super) struct Key {
    records: Records,
    regions: [u64; 5],
    inputs: [u64; 3],
    common: u64,
    ticked: u32,
    placement: Option<Declaration>,
    layout_generation: u64,
    placement_id: u64,
    program: u64,
    descriptor: u64,
    suite: u64,
    admission: Option<Admission>,
}

#[derive(PartialEq, Eq)]
struct Admission {
    program: [u8; 32],
    descriptor: [u8; 32],
    suite: HashSuite,
}

impl Chain<'_> {
    pub(super) fn key(&self) -> Key {
        let (regions, inputs) = self.native.allocation.addresses();
        Key {
            records: self.records,
            regions,
            inputs,
            common: self.native.binding.common,
            ticked: self.plan.native.ticked,
            placement: self.plan.placement.clone(),
            layout_generation: self.plan.identity.layout_generation,
            placement_id: self.plan.identity.placement,
            program: self.plan.identity.program,
            descriptor: self.plan.identity.descriptor,
            suite: self.plan.identity.suite,
            admission: self.plan.expected_history.map(|id| Admission {
                program: id.program,
                descriptor: id.descriptor,
                suite: id.suite,
            }),
        }
    }

    #[cfg(feature = "cuda")]
    pub fn finish_recording(self, recording: Recording<'_>) -> Result<Submission, KeccakGkrError> {
        let hosted = recording.into_hosted();
        let route = hosted.routed;
        self.require(Stage::Registered, route.writer.stream)?;
        route.check()?;
        if self.plan.placement.is_none()
            || !std::ptr::eq(route.plan, self.plan)
            || !std::ptr::eq(route.lease, self.native.allocation)
            || route.records != self.records
            || route.writer.vector != self.split.vector
            || route.writer.nonce != self.split.nonce
        {
            return Err(BAD);
        }
        Ok(Submission {
            key: self.key(),
            generation: self.native.generation(),
            stream: self.native.stream.ok_or(BAD)?,
            vector: self.split.vector,
            nonce: self.split.nonce,
            hosted: hosted.batch,
            state: Replay::Idle,
            native: self.native.finish_recording()?,
        })
    }
}

impl Key {
    pub(super) fn check(&self, bound: &Chain<'_>) -> Result<(), KeccakGkrError> {
        if bound.stage != Stage::Input || self != &bound.key() {
            return Err(BAD);
        }
        bound.native.check_generation()
    }
}

#[cfg(feature = "cuda")]
pub struct Submission {
    key: Key,
    native: NativeSubmission,
    generation: u64,
    stream: u64,
    vector: u32,
    nonce: u32,
    hosted: Batch,
    state: Replay,
}

#[cfg(feature = "cuda")]
struct Flight {
    writer: Writer,
    expected: Progress,
}

#[cfg(feature = "cuda")]
enum Replay {
    Idle,
    Running(Flight),
    Completed(Flight),
}

#[cfg(feature = "cuda")]
impl Submission {
    /// Include this range in the existing proof-wide status drain.
    pub fn completion_range(&self) -> (u64, usize) {
        (
            self.key.regions[4] + (6 << 20) + PROGRESS_OFFSET,
            size_of::<Progress>(),
        )
    }

    fn check_writer(&self, current: &Chain<'_>, writer: Writer) -> Result<(), KeccakGkrError> {
        self.key.check(current)?;
        current.history.check_stream(self.stream)?;
        if self.generation != current.native.generation()
            || !self.native.belongs_to(current.native.allocation)
        {
            return Err(BAD);
        }
        if writer.identity != current.plan.identity
            || writer.stream != self.stream
            || writer.duplex != current.native.binding.duplex
            || writer.vector != self.vector
            || writer.nonce != self.nonce
        {
            return Err(KeccakGkrError::Order(
                "current Keccak writer does not match capture",
            ));
        }
        Ok(())
    }

    /// Preview the captured output addresses solely for binding the
    /// current hosted schedule. No output can be consumed before drain.
    pub fn route<'a>(
        &self,
        current: &Chain<'a>,
        writer: Writer,
    ) -> Result<Routed<'a>, KeccakGkrError> {
        self.check_writer(current, writer)?;
        if current.revision != current.native.allocation.revision() {
            return Err(BAD);
        }
        Ok(current.route(writer, true))
    }

    /// # Safety
    /// Order the current invocation and history publication before launch.
    /// Keep the enclosing capture and all hosted addresses immutable through
    /// the drain. The allocation owner retains the history even on failure.
    pub unsafe fn submit(
        &mut self,
        current: &Chain<'_>,
        hosted: &Hosted<'_>,
        launch: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        let route = hosted.routed;
        self.check_writer(current, route.writer)?;
        route.check_binding()?;
        if !route.preview
            || !std::ptr::eq(route.plan, current.plan)
            || !std::ptr::eq(route.lease, current.native.allocation)
            || route.records != current.records
            || route.history.counts != current.history.counts
            || self.hosted != hosted.batch
            || matches!(self.state, Replay::Running(_))
        {
            return Err(KeccakGkrError::Order("Keccak hosted graph binding"));
        }
        let history = current.history.clone();
        let invocation = current.invocation()?;
        let expected =
            current
                .plan
                .expected(invocation, history.invocation, self.vector, self.nonce);
        self.native
            .submit_records(self.generation, current.plan.native(), history, launch)?;
        self.state = Replay::Running(Flight {
            writer: route.writer,
            expected,
        });
        Ok(())
    }

    /// A missing, stale or malformed drain poisons the native ticket.
    pub fn complete(
        &mut self,
        completion: Result<(u32, &[u8]), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        let Replay::Running(flight) = std::mem::replace(&mut self.state, Replay::Idle) else {
            return Err(BAD);
        };
        self.native.complete(
            self.generation,
            completion.and_then(|drain| flight.expected.check(drain)),
        )?;
        self.state = Replay::Completed(flight);
        Ok(())
    }

    /// Only the exact drained invocation can expose the new proof ranges.
    pub fn completed<'a>(&self, current: &Chain<'a>) -> Result<Routed<'a>, KeccakGkrError> {
        let Replay::Completed(flight) = &self.state else {
            return Err(BAD);
        };
        let writer = flight.writer;
        self.check_writer(current, writer)?;
        let revision = current.native.allocation.revision();
        if flight.expected.id != writer.identity.invocation(current.history.counts, revision)
            || current.revision.checked_add(1) != Some(revision)
        {
            return Err(BAD);
        }
        Ok(current.route(writer, false))
    }
}
