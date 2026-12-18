//! Resident Keccak record cut. The port replay lends two ranked sources until checkpoint
//! validation and retains their occurrence payloads until the last regeneration.
pub mod budget;
pub mod history;
pub use history::{History, HistoryIdentity};
mod progress;
use placement::Declaration;
pub use progress::Invocation;
pub(crate) use progress::Progress;
use progress::OFFSET as PROGRESS_OFFSET;
#[cfg(feature = "test-utils")]
#[path = "records/tests/host.rs"]
mod host;
pub mod links;
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(crate) use tests::large;
pub mod placement;
#[cfg(all(test, feature = "test-utils"))]
pub(in crate::keccak_gkr) mod tests;
use binary_jolt_arith::Layout;
use binary_jolt_prover::stages::link::keccak::framework::ShardPlan;
use binary_jolt_verifier::grinding::PhaseTable;
use binary_jolt_verifier::stages::link::keccak::{Routing, SplitTargets};
#[cfg(feature = "cuda")]
use std::cell::Cell;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub mod replay;
use super::resident::{AllocationSet, Binding, BoundPlan, Phase, ResidentPlan, CURSOR};
use super::split::{padding, Operation, Padding, Receipt, Split};
use super::{KeccakGkrBackend, KeccakGkrError};
use crate::device::schedule::ram::ports::{
    history::{KeccakPartition, KeccakPartitionExt},
    indexed::source::REPLAY_COMPLETE,
};

const BAD: KeccakGkrError = KeccakGkrError::Order("Keccak record binding");

/// The high two bits select the local flavour. Bases are remapped word indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Header {
    pub cycle_flags: u32,
    pub bases: [u32; 3],
}

/// Addresses of the ranked descriptors and immutable, densely ranked replay words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Source {
    pub ranked: u64,
    pub history: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub statement: [u8; 32],
    pub proof: u64,
    pub cut: u64,
    pub generation: u64,
    pub program: u64,
    pub suite: u64,
    pub descriptor: u64,
    pub placement: u64,
    pub layout_generation: u64,
    pub history_token: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Records {
    source: [Source; 2],
    headers: u64,
    s12: u64,
    evaluations: u64,
    nonce: u64,
    completion_magic: u64,
    live: [u32; 2],
    bits: [u32; 2],
    trace_bits: u32,
    ram_bits: u32,
    difficulty: [u32; 2],
    pad: Padding,
    fault: u64,
    completion: u64,
    invocation: u64,
    counters: [[u16; 2]; 2],
}
const _: () = assert!(size_of::<Records>() == 1496);

/// The record stage's two protected draws precede the GKR proof. The common vector writer reads only
/// the nonzero-difficulty nonce prefix. The split receipt is disjoint from it.
impl Records {
    pub fn checkpoints(&self) -> u64 {
        self.s12
    }
    pub fn evaluations(&self) -> u64 {
        self.evaluations
    }
    pub fn nonces(&self) -> (u64, [u32; 2]) {
        (self.nonce, self.difficulty)
    }
}

pub struct Plan {
    expected_history: Option<HistoryIdentity>,
    placement: Option<Declaration>,
    lease_generation: u64,
    native: ResidentPlan,
    layout: Layout,
    identity: Identity,
    bits: [u32; 2],
    live: [u32; 2],
    difficulty: [u32; 2],
}

impl KeccakGkrBackend {
    /// # Errors
    /// Rejects an invalid tick or bridge schedule and overflowing populations.
    pub fn records(
        identity: Identity,
        layout: &Layout,
        shards: ShardPlan,
        ticked: u32,
        bridge: bool,
    ) -> Result<Option<Plan>, KeccakGkrError> {
        // The Xbigint bridge must publish after its final device draw. A host writer alone
        // cannot attest to the state of the resident duplex.
        if bridge {
            return Err(KeccakGkrError::BridgeUnavailable);
        }
        let Some(batch) = shards.native() else {
            return if ticked == 0 { Ok(None) } else { Err(BAD) };
        };
        if batch.n() > 24 {
            return Err(BAD);
        }
        let shape = Routing::work_shape(batch).map_err(|_| BAD)?;
        let corners = shards.corners();
        let bits = corners.map(|x| x.map_or(0, |(k, _)| k.into()));
        let [a, b] = corners.map(|x| x.map(|(_, len)| len));
        let native = Self::resident_plan(shape, a, b, ticked)?.ok_or(BAD)?;
        let live = [a, b].map(|l| l.unwrap_or_default() as u32);
        let mut difficulty = [0; 2];
        let phases = PhaseTable::for_phases(Routing::native_phases(batch)).map_err(|_| BAD)?;
        for (out, (_, _, price)) in difficulty.iter_mut().zip(phases.phases()) {
            *out = price.map_or(0, |d| d.get().into());
            if *out > 9 {
                return Err(BAD);
            }
        }
        Ok(Some(Plan {
            expected_history: None,
            placement: None,
            lease_generation: identity.generation,
            native,
            layout: layout.clone(),
            identity,
            bits,
            live,
            difficulty,
        }))
    }
}

pub struct Chain<'a> {
    revision: u64,
    stage: Stage,
    pending: Option<Pending<'a>>,
    native: BoundPlan<'a>,
    plan: &'a Plan,
    records: Records,
    split: Split,
    history: History,
}

impl History {
    fn ranges(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        [
            (self.completion, 32),
            (self.fault, self.fault_bytes()),
            (self.invocation, size_of::<Invocation>()),
        ]
        .into_iter()
        .chain(KeccakPartition::ALL.into_iter().flat_map(move |kind| {
            let p = kind.index();
            let n = self.counts[p] as usize;
            [
                (self.source[p].ranked, n * size_of::<Header>()),
                (self.source[p].history, n * kind.stride() * size_of::<u64>()),
            ]
        }))
    }
}

impl Plan {
    /// Each proof receives a fresh history and invocation slot image.
    /// The storage generation changes only on allocation recovery.
    pub fn on_lease(mut self, generation: u64) -> Self {
        self.lease_generation = generation;
        self
    }
    pub fn native(&self) -> &ResidentPlan {
        &self.native
    }
    /// The caller owns the replay directory and both immutable histories. Headers
    /// are the only additional retained allocation outside the GKR graph.
    pub fn header_bytes(&self) -> usize {
        (size_of::<Header>() * (self.live[0] + self.live[1]) as usize).next_multiple_of(256)
    }

    /// # Errors
    /// Reject stale placement, missing populations, pointer aliasing and
    /// dimensions wider than the checked header or RAM ABI.
    pub fn bind<'a>(
        &'a self,
        lease: &'a AllocationSet,
        history: History,
        headers: u64,
        common: Option<u64>,
    ) -> Result<Chain<'a>, KeccakGkrError> {
        history.validate(self)?;
        if history.ram_bits as usize != self.layout.log_K_ram()
            || history.lowest != self.layout.lowest_address()
        {
            return Err(BAD);
        }
        let extra = [(headers, self.header_bytes())]
            .into_iter()
            .chain(self.placement.as_ref().map(Declaration::range))
            .chain(history.ranges());
        let mut native =
            self.native
                .bind_with_ranges(lease, self.lease_generation, common, extra)?;
        lease.check_record_ranges(self.native.region_bytes(), self.header_bytes(), headers)?;
        native.binding.invocation = history.invocation;
        native.binding.progress = native.binding.control + (6 << 20) + PROGRESS_OFFSET;
        let b = &native.binding;
        let receipt = b.control + (6 << 20);
        let records = Records {
            source: history.source,
            fault: history.fault,
            counters: history.counters,
            completion: history.completion,
            invocation: history.invocation,
            headers,
            s12: b.rows[0],
            evaluations: receipt + 12288,
            nonce: receipt + 13312,
            completion_magic: REPLAY_COMPLETE,
            live: self.live,
            bits: self.bits,
            trace_bits: history.trace_bits,
            ram_bits: history.ram_bits,
            difficulty: self.difficulty,
            pad: *padding()?,
        };
        let split = Split {
            bits: self.bits,
            live: self.live,
            headers,
            s12: records.s12,
            evaluations: records.evaluations,
            receipt,
            vector: 0,
            nonce: 0,
            expected: records.pad.counts(self.bits),
        };
        Ok(Chain {
            revision: lease.revision(),
            stage: Stage::Input,
            pending: None,
            native,
            plan: self,
            history,
            records,
            split,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Input,
    Projected,
    Native,
    Pending,
    Registered,
    Failed,
}

/// Proof-scoped handoff. The two cursors are slot offsets in the same
/// exclusive writer. Only X may advance them while registration is pending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Writer {
    pub identity: Identity,
    pub stream: u64,
    pub duplex: u64,
    pub vector: u32,
    pub nonce: u32,
}

#[derive(Clone, Copy)]
pub struct Pending<'a> {
    lease: &'a AllocationSet,
    revision: u64,
    start: Writer,
    receipt: u64,
}

impl Pending<'_> {
    fn matches(&self, other: &Self) -> bool {
        std::ptr::eq(self.lease, other.lease)
            && self.revision == other.revision
            && self.start == other.start
            && self.receipt == other.receipt
    }
}

/// Reference to the immutable split factors and subsequently registered
/// gathers in the endpoint region. Never download the factor tables.
pub struct Routed<'a> {
    revision: u64,
    preview: bool,
    #[cfg(feature = "cuda")]
    recording: Cell<bool>,
    writer: Writer,
    receipt: u64,
    records: Records,
    regions: [u64; 5],
    lease: &'a AllocationSet,
    plan: &'a Plan,
    history: History,
}

impl Routed<'_> {
    pub fn progress(&self) -> Result<u64, KeccakGkrError> {
        self.check()?;
        Ok(self.receipt + PROGRESS_OFFSET)
    }

    fn check(&self) -> Result<(), KeccakGkrError> {
        if self.preview {
            return Err(KeccakGkrError::Order("unsubmitted Keccak outputs"));
        }
        self.check_binding()
    }

    fn check_binding(&self) -> Result<(), KeccakGkrError> {
        if self.revision != self.lease.revision() {
            return Err(KeccakGkrError::Order("recycled Keccak outputs"));
        }
        self.lease.check(self.plan.lease_generation)?;
        self.history.check_stream(self.writer.stream)
    }
    pub fn writer(&self) -> Result<Writer, KeccakGkrError> {
        self.check()?;
        Ok(self.writer)
    }

    pub fn records(&self) -> Result<&Records, KeccakGkrError> {
        self.check()?;
        Ok(&self.records)
    }

    pub fn proof_range(&self) -> Result<(u64, usize), KeccakGkrError> {
        self.check()?;
        let [short, sponge] = self.records.bits.map(|k| usize::from(k != 0));
        Ok((
            self.receipt + std::mem::offset_of!(Receipt, proof) as u64,
            16 * SplitTargets::field_count(short + sponge, short != 0).ok_or(BAD)?,
        ))
    }
}

#[cfg(feature = "cuda")]
// SAFETY: CUDA copies the repr(C) binding and record pointers into kernel arguments.
unsafe extern "C" {
    fn bjk_cuda_records(
        binding: *const Binding,
        records: *const Records,
        stream: u64,
        op: u32,
    ) -> i32;
}

impl<'a> Chain<'a> {
    /// Publish this image before dispatch. Both direct recording and
    /// ticket submission advance the allocation exactly once, before use.
    pub fn invocation(&self) -> Result<Invocation, KeccakGkrError> {
        if self.stage != Stage::Input || self.revision != self.native.allocation.revision() {
            return Err(BAD);
        }
        self.native.check_generation()?;
        let next = self.revision.checked_add(1).ok_or(BAD)?;
        Ok(self.plan.identity.invocation(self.history.counts, next))
    }

    pub fn status(&self) -> u64 {
        self.native.binding.control + CURSOR
    }
    pub fn phase(&self) -> Phase {
        self.native.phase()
    }
    pub fn tick_result(&self) -> Option<(u64, u64, [u64; 3])> {
        self.require(Stage::Native, self.native.stream?).ok()?;
        self.native.tick_result()
    }

    fn require(&self, stage: Stage, stream: u64) -> Result<(), KeccakGkrError> {
        if self.stage != stage
            || self.revision != self.native.allocation.revision()
            || self.native.generation() != self.plan.lease_generation
            || self.native.stream.is_some_and(|s| s != stream)
        {
            return Err(BAD);
        }
        self.history.check_stream(stream)?;
        self.native.check_generation()
    }

    /// # Safety
    /// Bind a live capture stream, exclusive GKR lease and indexed replay views
    /// valid through their last consumers. Host tests use owned fixture slices.
    unsafe fn launch(&mut self, stream: u64, head: bool) -> Result<(), KeccakGkrError> {
        self.require(if head { Stage::Projected } else { Stage::Input }, stream)?;
        self.stage = Stage::Failed;
        if !head {
            self.revision = self.native.allocation.begin_recording()?;
        }
        self.native.stream = Some(stream);
        let binding = &raw const self.native.binding;
        match stream {
            #[cfg(feature = "test-utils")]
            0 => {
                // SAFETY: zero stream is reserved to the explicit host fixture methods.
                unsafe { host::bjk_host_records(binding, &raw const self.records, head.into()) };
            }
            #[cfg(feature = "cuda")]
            1.. => {
                // SAFETY: caller retains the indexed source, checkpoint and GKR leases.
                let status = unsafe {
                    bjk_cuda_records(binding, &raw const self.records, stream, head.into())
                };
                if status != 0 {
                    return Err(KeccakGkrError::Driver {
                        operation: "Keccak records",
                        status,
                    });
                }
            }
            #[cfg(not(all(feature = "cuda", feature = "test-utils")))]
            _ => return Err(BAD),
        }
        if head {
            self.native.advance()?;
            self.stage = Stage::Native;
        } else {
            self.stage = Stage::Projected;
        }
        Ok(())
    }

    /// # Safety
    /// Capture on the lease's stream with a live Indexed accessor per
    /// nonempty source. Keep the replay's payload until the final placed read.
    #[cfg(feature = "cuda")]
    pub unsafe fn project(&mut self, stream: u64) -> Result<Records, KeccakGkrError> {
        if stream == 0 {
            return Err(BAD);
        }
        // SAFETY: the caller owns the enclosing capture and all indexed views.
        unsafe { self.launch(stream, false) }?;
        Ok(self.records)
    }

    /// # Safety
    /// Invoke after the placement and trace-root dependencies. T orders
    /// peer phases and retains the same stream and duplex through the tail.
    #[cfg(feature = "cuda")]
    pub unsafe fn record_next(&mut self, stream: u64) -> Result<(), KeccakGkrError> {
        if stream == 0 {
            return Err(BAD);
        }
        if self.stage == Stage::Projected {
            // SAFETY: the placement dependency has completed on this stream.
            return unsafe { self.launch(stream, true) };
        }
        self.require(Stage::Native, stream)?;
        // SAFETY: capture continues on the original stream with the same lease.
        unsafe { self.native.record_next(stream, self.plan.lease_generation) }
    }

    /// # Safety
    /// Order after native tail and peer leaf binding. The receipt and
    /// duplex stay live through registration.
    pub unsafe fn split(&mut self, writer: Writer) -> Result<Pending<'a>, KeccakGkrError> {
        self.require(Stage::Native, writer.stream)?;
        if self.native.phase() != Phase::Finished
            || writer.identity != self.plan.identity
            || writer.duplex != self.native.binding.duplex
        {
            return Err(BAD);
        }
        self.stage = Stage::Failed;
        self.split.vector = writer.vector;
        self.split.nonce = writer.nonce;
        // SAFETY: only native_host completes on stream zero. The proof still owns the GKR graph.
        unsafe {
            self.split
                .dispatch(&self.native.binding, writer.stream, Operation::Split)
        }?;
        self.stage = Stage::Pending;
        let pending = Pending {
            lease: self.native.allocation,
            revision: self.revision,
            start: writer,
            receipt: self.split.receipt,
        };
        self.pending = Some(pending);
        Ok(pending)
    }

    /// # Safety
    /// Preserve the result through the last RAM consumer.
    pub unsafe fn register(&mut self, pending: Pending<'a>) -> Result<Routed<'a>, KeccakGkrError> {
        self.require(Stage::Pending, pending.start.stream)?;
        if !self.pending.is_some_and(|p| p.matches(&pending)) {
            return Err(BAD);
        }
        let writer = pending.start;
        self.stage = Stage::Failed;
        // SAFETY: the matching split retained these ranges and the ordered stream.
        unsafe {
            self.split
                .dispatch(&self.native.binding, writer.stream, Operation::Register)
        }?;
        self.stage = Stage::Registered;
        Ok(self.route(writer, false))
    }

    fn route(&self, writer: Writer, preview: bool) -> Routed<'a> {
        Routed {
            revision: self.native.allocation.revision(),
            preview,
            #[cfg(feature = "cuda")]
            recording: Cell::new(self.stage == Stage::Registered),
            lease: self.native.allocation,
            plan: self.plan,
            history: self.history.clone(),
            writer,
            receipt: self.split.receipt,
            records: self.records,
            regions: self.native.allocation.addresses().0,
        }
    }
}
