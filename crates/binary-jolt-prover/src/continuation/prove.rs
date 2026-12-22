use super::{
    AssembledChunk, CertificateWorker, ChunkAssembler, ChunkBuilder, ChunkSealer, ChunkWitness,
    ChunkingError, PendingChunk,
};
use crate::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    prover::{CpuBackend, ProvingBackend},
};
use binary_jolt_arith::{straddle::StraddleCycle, CycleFacts};
use binary_jolt_isa::PortCycle;
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution, continuation::Continuation, join::ChunkProof,
    snapshot::SnapshotCertificate, statement::Statement,
};
use jolt_field::F128;
use std::io::Result as IoResult;
use std::ops::Range;
use std::time::{Duration, Instant};

impl<'a, S: BitsCommitmentProver> ChunkAssembler<'a, S> {
    pub(super) fn prepare_backend(
        &mut self,
        backend: &'a impl ProvingBackend,
    ) -> Result<(), ChunkingError> {
        backend.check_program(self.preprocessing.bytecode())?;
        self.snapshots = backend.continuation_snapshots();
        Ok(())
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    /// Proves and releases each witness, retaining only the preceding cut's oracle.
    pub fn into_prover(self, backend: &'a BinaryJoltBackend<F128>) -> ChunkProver<'a, S> {
        self.pair(backend, &CpuBackend)
    }

    /// Uses the borrowed proving session for each chunk, including its
    /// resident snapshot support when available.
    pub fn into_prover_with_backend<B: ProvingBackend>(
        mut self,
        backend: &'a BinaryJoltBackend<F128>,
        proving: &'a B,
    ) -> Result<ChunkProver<'a, S, B>, ChunkingError> {
        if self.assembly.snapshots.is_none() {
            self.assembly.prepare_backend(proving)?;
        }
        Ok(self.pair(backend, proving))
    }

    fn pair<B: ProvingBackend>(
        mut self,
        backend: &'a BinaryJoltBackend<F128>,
        proving: &'a B,
    ) -> ChunkProver<'a, S, B> {
        // The selected declaration travels to the sealer on the admission.
        if self.cut.has_run_profile() {
            self.assembly.admit = true;
        }
        let assembly = &mut self.assembly;
        let mut sealer = ChunkSealer::new_with_backend(
            assembly.preprocessing,
            assembly.parameters,
            assembly.identity,
            backend,
            proving,
        );
        sealer.advice = assembly.advice.as_mut().map(|advice| advice.split());
        ChunkProver {
            builder: self,
            sealer,
        }
    }
}

/// A proof and, after the first chunk, the certificate joining its predecessor.
/// Consumers may publish and drop these immediately. A run is complete only
/// after the terminal chunk succeeds; a prefix is never a completed execution.
pub struct ProvenChunk {
    pub chunk: ChunkProof,
    pub certificate: Option<SnapshotCertificate>,
}

fn terminal(statement: &Statement) -> bool {
    !statement
        .continuation
        .as_ref()
        .is_some_and(Continuation::has_output)
}

impl ChunkWitness {
    pub fn is_terminal(&self) -> bool {
        terminal(&self.statement)
    }
}

impl AssembledChunk {
    pub fn is_terminal(&self) -> bool {
        terminal(self.statement())
    }
}

impl ProvenChunk {
    pub fn is_terminal(&self) -> bool {
        terminal(&self.chunk.statement)
    }
}

/// Synchronous fact-to-proof pipeline. No previous witness or proof is retained.
/// Individual proofs are verified to derive certificate requests. Whole-execution
/// admission and seam verification still belong to the verifier's `join::compose`.
pub struct ChunkProver<'a, S: BitsCommitmentProver, B: ProvingBackend = CpuBackend> {
    pub(super) builder: ChunkBuilder<'a, S>,
    pub(super) sealer: ChunkSealer<'a, S, B>,
}

impl<'a, S: BitsCommitmentProver, B: ProvingBackend> ChunkProver<'a, S, B> {
    /// The context for verifying advised chunks. The first cut selects the
    /// continuation context before it returns a proof.
    pub fn advised_execution(&self) -> Option<&CheckedAdvisedExecution> {
        self.sealer.advised_execution()
    }

    /// Separates trace/witness construction from ordered proof and certificate work.
    /// A bounded producer can prepare and admit the next witness while the sealer proves.
    pub fn into_parts(self) -> (ChunkBuilder<'a, S>, ChunkSealer<'a, S, B>) {
        let builder = self.builder.admitting();
        (builder, self.sealer)
    }

    /// A blocking handoff lets the scout assembler reuse cut k's columns for k + 2.
    #[doc(hidden)]
    pub fn into_overlapped_parts(self) -> (ChunkBuilder<'a, S>, ChunkSealer<'a, S, B>) {
        self.into_overlapped_parts_with_capacity(1)
    }

    /// Like [`Self::into_overlapped_parts`], retaining up to `capacity` retired witnesses.
    #[doc(hidden)]
    pub fn into_overlapped_parts_with_capacity(
        self,
        capacity: usize,
    ) -> (ChunkBuilder<'a, S>, ChunkSealer<'a, S, B>) {
        let (mut builder, mut sealer) = self.into_parts();
        if builder.assembly.snapshots.is_some() {
            builder.assembly.retirement = Some(sealer.recycle_columns(capacity));
        }
        (builder, sealer)
    }

    /// Queues a batch's port calls before its facts.
    pub fn queue_port_calls(&mut self, calls: &[PortCycle]) -> Result<(), ChunkingError> {
        self.queue_ports(calls, &[])
    }

    /// Queues a batch's port calls and fused straddles before its facts.
    pub fn queue_ports(
        &mut self,
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<(), ChunkingError> {
        let result = self.builder.queue_ports(calls, straddles);
        if result.is_err() {
            self.sealer.close();
        }
        result
    }

    pub fn push(&mut self, fact: CycleFacts) -> Result<Option<ProvenChunk>, ChunkingError> {
        let result = (|| {
            self.builder
                .push_assembled(fact)?
                .map(|chunk| self.sealer.prove_assembled(chunk, None)?.finish())
                .transpose()
        })();
        self.close_on_error(result)
    }

    fn close_on_error<T>(&mut self, result: Result<T, ChunkingError>) -> Result<T, ChunkingError> {
        result.inspect_err(|_| {
            self.builder.cut.fail();
            self.sealer.close();
        })
    }

    /// At EOF, publish one proof at a time until [`ProvenChunk::is_terminal`].
    /// A later refusal leaves already published proofs available to the caller.
    pub fn finish_next(&mut self) -> Result<ProvenChunk, ChunkingError> {
        self.drain_one(None)
    }

    /// Repeat with the same stall. Only the terminal witness checks and uses it.
    pub fn finish_next_with_stall(
        &mut self,
        stall: CycleFacts,
    ) -> Result<ProvenChunk, ChunkingError> {
        self.drain_one(Some(stall))
    }

    fn drain_one(&mut self, stall: Option<CycleFacts>) -> Result<ProvenChunk, ChunkingError> {
        let result = self
            .builder
            .finish_next_assembled(stall)
            .and_then(|chunk| self.sealer.prove_assembled(chunk, None)?.finish());
        self.close_on_error(result)
    }

    /// Finish when only the terminal chunk remains. Use [`Self::finish_next`]
    /// for profiled runs, which can have additional cuts at EOF.
    pub fn finish(self) -> Result<ProvenChunk, ChunkingError> {
        self.finish_with(None)
    }

    /// Uses the adapter's canonical stall only for final-chunk padding, under
    /// the same checks as [`ChunkBuilder::finish_with_stall`].
    pub fn finish_with_stall(self, stall: CycleFacts) -> Result<ProvenChunk, ChunkingError> {
        self.finish_with(Some(stall))
    }

    fn finish_with(mut self, stall: Option<CycleFacts>) -> Result<ProvenChunk, ChunkingError> {
        let chunk = self.builder.finish_assembled(stall)?;
        self.sealer.prove_assembled(chunk, None)?.finish()
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::check_eof_proofs;

/// One ordered chunk released from [`OverlappedStream`] with its own seal and
/// worker-wait intervals separated from neighboring cuts.
pub struct StreamChunk {
    pub proven: ProvenChunk,
    pub index: usize,
    pub seal: Duration,
    pub seal_interval: Range<Instant>,
    pub certificate_wait: Option<Duration>,
    pub certificate_wait_interval: Option<Range<Instant>>,
}

struct PendingEntry {
    chunk: PendingChunk,
    index: usize,
    seal: Duration,
    seal_interval: Range<Instant>,
}

/// Ordered continuation stream driver overlapping at most one in-flight
/// incoming seam certificate on [`CertificateWorker`] with the next cut's sealing.
///
/// Cut 0 has no incoming certificate and publishes immediately; each subsequent
/// cut overlaps its seam opening with the next cut's sealing and finishes in
/// strict cut order. Any error closes the sealer and cancels/drains the worker.
pub struct OverlappedStream {
    worker: CertificateWorker,
    pending: Option<PendingEntry>,
    next_index: usize,
    failed: bool,
}

impl OverlappedStream {
    /// Starts the private certificate worker outside Rayon.
    pub fn new() -> Result<Self, ChunkingError> {
        Self::new_with_worker(CertificateWorker::new())
    }

    /// Starts the private certificate worker outside Rayon with warm teardown policy.
    pub fn new_warm() -> Result<Self, ChunkingError> {
        Self::new_with_worker(CertificateWorker::new_warm())
    }

    fn new_with_worker(worker: IoResult<CertificateWorker>) -> Result<Self, ChunkingError> {
        let worker = worker.map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))?;
        Ok(Self {
            worker,
            pending: None,
            next_index: 0,
            failed: false,
        })
    }

    /// Seals `chunk` on `sealer`, submits any incoming seam certificate to the
    /// worker, and releases the next chunk ready for ordered publication.
    pub fn push<S: BitsCommitmentProver, B: ProvingBackend>(
        &mut self,
        sealer: &mut ChunkSealer<'_, S, B>,
        chunk: AssembledChunk,
    ) -> Result<Option<StreamChunk>, ChunkingError> {
        if self.failed {
            return Err(ChunkingError::Dimension);
        }
        let seal_start = Instant::now();
        let pending = match sealer.prove_overlapped(chunk, &mut self.worker) {
            Ok(pending) => pending,
            Err(error) => {
                self.cancel(sealer);
                return Err(error);
            }
        };
        let seal_end = Instant::now();
        let seal = seal_end.saturating_duration_since(seal_start);
        let seal_interval = seal_start..seal_end;
        let cut = pending
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(0, Continuation::index) as usize;
        if cut != self.next_index {
            self.cancel(sealer);
            return Err(ChunkingError::Dimension);
        }
        self.next_index += 1;
        if pending.certificate.is_none() {
            if self.pending.is_some() {
                self.cancel(sealer);
                return Err(ChunkingError::Dimension);
            }
            let proven = match pending.finish() {
                Ok(proven) => proven,
                Err(error) => {
                    self.cancel(sealer);
                    return Err(error);
                }
            };
            return Ok(Some(StreamChunk {
                proven,
                index: cut,
                seal,
                seal_interval,
                certificate_wait: None,
                certificate_wait_interval: None,
            }));
        }
        let previous = self.pending.replace(PendingEntry {
            chunk: pending,
            index: cut,
            seal,
            seal_interval,
        });
        let Some(previous) = previous else {
            return Ok(None);
        };
        self.resolve_entry(sealer, previous).map(Some)
    }

    /// Finishes the final overlapped chunk after the producer completes cleanly.
    pub fn drain<S: BitsCommitmentProver, B: ProvingBackend>(
        &mut self,
        sealer: &mut ChunkSealer<'_, S, B>,
    ) -> Result<Option<StreamChunk>, ChunkingError> {
        if self.failed {
            return Err(ChunkingError::Dimension);
        }
        let Some(last) = self.pending.take() else {
            return Ok(None);
        };
        self.resolve_entry(sealer, last).map(Some)
    }

    /// Closes `sealer`, drops any buffered pending chunk, and cancels/drains the
    /// certificate worker so no stale or partial result can be released.
    pub fn cancel<S: BitsCommitmentProver, B: ProvingBackend>(
        &mut self,
        sealer: &mut ChunkSealer<'_, S, B>,
    ) {
        if self.worker.is_warm() {
            crate::prover::latch_warm_teardown(true);
        }
        self.failed = true;
        self.pending = None;
        sealer.close();
        self.worker.cancel_and_drain();
    }

    fn resolve_entry<S: BitsCommitmentProver, B: ProvingBackend>(
        &mut self,
        sealer: &mut ChunkSealer<'_, S, B>,
        entry: PendingEntry,
    ) -> Result<StreamChunk, ChunkingError> {
        let wait_start = Instant::now();
        match entry.chunk.finish() {
            Ok(proven) => {
                let wait_end = Instant::now();
                Ok(StreamChunk {
                    proven,
                    index: entry.index,
                    seal: entry.seal,
                    seal_interval: entry.seal_interval,
                    certificate_wait: Some(wait_end.saturating_duration_since(wait_start)),
                    certificate_wait_interval: Some(wait_start..wait_end),
                })
            }
            Err(error) => {
                self.cancel(sealer);
                Err(error)
            }
        }
    }
}

impl Drop for OverlappedStream {
    fn drop(&mut self) {
        if self.pending.take().is_some() || self.failed {
            if self.worker.is_warm() {
                crate::prover::latch_warm_teardown(true);
            }
            self.worker.cancel_and_drain();
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "overlapped stream parity and cancellation tests"
)]
mod overlap_tests {
    use super::*;
    use crate::continuation::{ContinuationSnapshots, ResidentSnapshot, SnapshotSlotSide};
    use crate::prover::{ProverPreprocessing, TraceRows};
    use crate::witness_fixtures::asm;
    use binary_jolt_arith::{Addon, Configuration, TraceExponent, SHEET_COLUMNS};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_pcs::snapshot::Snapshot;
    use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
    use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        commitment::BitsCommitmentScheme,
        program::{MachineConfig, ProgramMode},
        snapshot::{SnapshotContext, SnapshotIdentity, SnapshotRequest},
        statement::{CheckedInputs, Statement},
        whir::WhirBits,
    };
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_program::execution::TraceInputs;
    use std::io::Error as IoError;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier, Mutex,
    };
    use std::thread::{self, ThreadId};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    struct OverlapSnapshot {
        inner: Snapshot,
        fail_open: bool,
        worker_entered: Option<Arc<Barrier>>,
        cancelled: Arc<AtomicBool>,
    }

    impl ResidentSnapshot for OverlapSnapshot {
        fn identity(&self) -> SnapshotIdentity {
            self.inner.identity()
        }

        fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }

        fn prove_certificate(
            self: Box<Self>,
            context: &SnapshotContext,
            out: &SnapshotRequest,
            input: &SnapshotRequest,
            seals: &[[u8; 32]; 2],
        ) -> Result<SnapshotCertificate, ChunkingError> {
            if let Some(barrier) = self.worker_entered {
                let _ = barrier.wait();
            }
            if self.fail_open {
                return Err(ChunkingError::Dimension);
            }
            Ok(self.inner.prove_certificate(context, out, input, seals)?)
        }
    }

    struct OverlapSnapshots {
        fail_cut: Option<u32>,
        overlap_barrier: Option<Arc<Barrier>>,
        overlap_observed: AtomicBool,
        commits: AtomicUsize,
        ingress_runs: AtomicUsize,
        cancelled: Arc<AtomicBool>,
    }

    impl ContinuationSnapshots for OverlapSnapshots {
        fn commit(
            &self,
            image: &[u64],
            used_words: usize,
        ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
            let cut = self.commits.fetch_add(1, Ordering::Relaxed) as u32;
            let inner = Snapshot::commit_extent(image, used_words)?;
            Ok(Box::new(OverlapSnapshot {
                inner,
                fail_open: self.fail_cut == Some(cut),
                worker_entered: (cut == 0).then(|| self.overlap_barrier.clone()).flatten(),
                cancelled: Arc::clone(&self.cancelled),
            }))
        }

        fn columns(
            &self,
            _: SnapshotIdentity,
            _: &[F128],
        ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
            Ok(None)
        }

        fn columns_for_cut(
            &self,
            cut: u32,
            side: SnapshotSlotSide,
            snapshot: SnapshotIdentity,
            row: &[F128],
        ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
            let _ = (cut, side, snapshot, row);
            Ok(None)
        }
    }

    struct OverlapBackend {
        snapshots: OverlapSnapshots,
    }

    impl ProvingBackend for OverlapBackend {
        type Oracle<S: BitsCommitmentProver> = S::DispatchState;
        type Resident = ();

        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
            state
        }

        fn host_state<S: BitsCommitmentProver>(
            state: S::DispatchState,
        ) -> Result<S::DispatchState, S::DispatchState> {
            Ok(state)
        }

        fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
            Some(&self.snapshots)
        }

        fn ingress<'a, S: BitsCommitmentScheme>(
            &self,
            checked: &CheckedInputs<'_, S>,
            rows: TraceRows<'a>,
        ) -> Result<TraceRows<'a>, BinaryJoltProverError> {
            let _ = self.snapshots.ingress_runs.fetch_add(1, Ordering::AcqRel);
            // Cut 2 enters sealing while cut 1's seam (from cut 0's snapshot) is opening on the worker.
            let index = checked.continuation().map_or(0, Continuation::index);
            if index == 2 {
                if let Some(barrier) = &self.snapshots.overlap_barrier {
                    let _ = barrier.wait();
                    self.snapshots
                        .overlap_observed
                        .store(true, Ordering::Release);
                }
            }
            Ok(rows)
        }
    }

    // keep: (c) OverlappedStream overlaps seam certificate opening with the next cut, preserves CPU wire parity, and cancels on error
    #[test]
    fn overlapped_stream_publishes_in_order_overlaps_worker_and_cancels_on_error() {
        let cfg = Configuration::RV64I.with(Addon::M);
        let mut words = vec![asm::addi(0, 0, 0); 66];
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let row = rows::fixture(cfg, 2).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let program = preprocess_with_configuration(
            &elf,
            MemoryConfig {
                max_input_size: 0,
                max_output_size: 16,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 256,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::Strict,
            cfg,
        )
        .unwrap();
        let bytecode = program.bytecode;
        let execution = trace_adapt(
            &elf,
            &[],
            &program.memory_config,
            DecodeMode::Strict,
            &bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
            bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        let stmt = Statement {
            continuation: None,
            device: execution.device,
        };
        let facts = &execution.trace.facts[..words.len()];
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let build = || {
            ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params).unwrap()
        };

        // 1. Synchronous CPU baseline (3 chunks: First, Middle, Last).
        let mut cpu = build().into_prover(&kernels);
        let mut cpu_wire = Vec::new();
        let vp = prep.verifier();
        let encode = |mut p: ProvenChunk| {
            let seal = p.verify_receipt(vp, None).unwrap().seal().unwrap();
            let cert = p.take_certificate_wire().unwrap().map(|w| w.bytes);
            let proof = p.chunk.proof;
            (proof, cert, seal)
        };
        for &fact in facts {
            if let Some(p) = cpu.push(fact).unwrap() {
                cpu_wire.push(encode(p));
            }
        }
        cpu_wire.push(encode(cpu.finish().unwrap()));
        assert_eq!(cpu_wire.len(), 3);

        // 2. OverlappedStream with barrier proving cut 1's cert opens concurrently with cut 2's seal.
        let barrier = Arc::new(Barrier::new(2));
        let backend = OverlapBackend {
            snapshots: OverlapSnapshots {
                fail_cut: None,
                overlap_barrier: Some(barrier),
                overlap_observed: AtomicBool::new(false),
                commits: AtomicUsize::new(0),
                ingress_runs: AtomicUsize::new(0),
                cancelled: Arc::new(AtomicBool::new(false)),
            },
        };
        let (mut builder, mut sealer) = build()
            .into_prover_with_backend(&kernels, &backend)
            .unwrap()
            .into_parts();
        let mut stream = OverlappedStream::new().unwrap();
        let mut overlapped_wire = Vec::new();
        let mut intervals = Vec::new();
        let mut record_ready = |ready: StreamChunk| {
            assert_eq!(ready.index, overlapped_wire.len());
            assert_eq!(ready.certificate_wait.is_some(), ready.index > 0);
            assert_eq!(ready.certificate_wait_interval.is_some(), ready.index > 0);
            // Cut 2 seals before cut 1 publishes, so cumulative backend counters reach 3 while published is 2.
            let seen_ingress = backend.snapshots.ingress_runs.load(Ordering::Acquire);
            let expected_ingress = if ready.index == 0 { 1 } else { 3 };
            assert_eq!(seen_ingress, expected_ingress);
            intervals.push((ready.seal_interval, ready.certificate_wait_interval));
            overlapped_wire.push(encode(ready.proven));
        };
        for &fact in facts {
            if let Some(chunk) = builder.push_assembled(fact).unwrap() {
                if let Some(ready) = stream.push(&mut sealer, chunk).unwrap() {
                    record_ready(ready);
                }
            }
        }
        let last_chunk = builder.finish_assembled(None).unwrap();
        if let Some(ready) = stream.push(&mut sealer, last_chunk).unwrap() {
            record_ready(ready);
        }
        if let Some(ready) = stream.drain(&mut sealer).unwrap() {
            record_ready(ready);
        }
        assert!(backend.snapshots.overlap_observed.load(Ordering::Acquire));
        assert_eq!(backend.snapshots.ingress_runs.load(Ordering::Acquire), 3);
        assert_eq!(overlapped_wire, cpu_wire);
        assert!(intervals[0].0.end <= intervals[1].0.start);
        assert!(intervals[1].0.end <= intervals[2].0.start);
        let wait1 = intervals[1].1.as_ref().unwrap();
        let wait2 = intervals[2].1.as_ref().unwrap();
        assert!(intervals[2].0.end <= wait1.start);
        assert!(wait1.end <= wait2.start);

        // 3. Worker failure on cut 1 cancels stream and stops publication before cut 2.
        let cancelled = Arc::new(AtomicBool::new(false));
        let failing = OverlapBackend {
            snapshots: OverlapSnapshots {
                fail_cut: Some(0),
                overlap_barrier: None,
                overlap_observed: AtomicBool::new(false),
                commits: AtomicUsize::new(0),
                ingress_runs: AtomicUsize::new(0),
                cancelled: Arc::clone(&cancelled),
            },
        };
        let (mut builder, mut sealer) = build()
            .into_prover_with_backend(&kernels, &failing)
            .unwrap()
            .into_parts();
        let mut stream = OverlappedStream::new().unwrap();
        let mut err = None;
        let mut published = 0;
        for &fact in facts {
            if let Some(chunk) = builder.push_assembled(fact).unwrap() {
                match stream.push(&mut sealer, chunk) {
                    Ok(Some(_)) => published += 1,
                    Ok(None) => {}
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
        }
        if err.is_none() {
            let last_chunk = builder.finish_assembled(None).unwrap();
            match stream.push(&mut sealer, last_chunk) {
                Ok(_) => err = stream.drain(&mut sealer).err(),
                Err(e) => err = Some(e),
            }
        }
        assert!(err.is_some());
        assert_eq!(published, 1);
    }

    #[derive(Clone, Copy)]
    enum CommitFault {
        Error,
        Panic,
    }

    struct FaultSnapshots(CommitFault);

    impl ContinuationSnapshots for FaultSnapshots {
        #[expect(
            clippy::panic,
            reason = "injected snapshot commit panic verifies Scheme error mapping"
        )]
        fn commit(&self, _: &[u64], _: usize) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
            match self.0 {
                CommitFault::Error => Err(ChunkingError::Stall),
                CommitFault::Panic => panic!("injected snapshot commit panic"),
            }
        }

        fn columns(
            &self,
            _: SnapshotIdentity,
            _: &[F128],
        ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
            Ok(None)
        }
    }

    struct FaultBackend {
        snapshots: FaultSnapshots,
    }

    impl ProvingBackend for FaultBackend {
        type Oracle<S: BitsCommitmentProver> = S::DispatchState;
        type Resident = ();

        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
            state
        }

        fn host_state<S: BitsCommitmentProver>(
            state: S::DispatchState,
        ) -> Result<S::DispatchState, S::DispatchState> {
            Ok(state)
        }

        fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
            Some(&self.snapshots)
        }
    }

    fn two_chunk_scout_fixture() -> (
        ProverPreprocessing<WhirBits>,
        Statement,
        BinaryJoltProgram,
        MemoryConfig,
    ) {
        let cfg = Configuration::RV64I.with(Addon::M);
        let mut words = vec![asm::addi(0, 0, 0); 35];
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let row = rows::fixture(cfg, 2).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let mem = MemoryConfig {
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 4096,
            program_size: None,
        };
        let program = preprocess_with_configuration(&elf, mem, DecodeMode::Strict, cfg).unwrap();
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(elf, cfg.source_profile());
        let mem_cfg = program.memory_config;
        let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        let stmt = Statement {
            continuation: None,
            device: JoltDevice::new(&mem_cfg),
        };
        (prep, stmt, source, mem_cfg)
    }

    // keep: (b) chunk-0 snapshot commit errors and panics leave assembler state unchanged
    #[test]
    fn deferred_chunk0_commit_error_and_panic_leave_assembler_unchanged() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        for fault in [CommitFault::Error, CommitFault::Panic] {
            let backend = FaultBackend {
                snapshots: FaultSnapshots(fault),
            };
            let (builder, _sealer) =
                ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                    .unwrap()
                    .admitting()
                    .into_prover_with_backend(&kernels, &backend)
                    .unwrap()
                    .into_parts();
            let mut checked_chunk0 = false;
            let result = builder
                .plan_execution(
                    |domains, image| {
                        let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                        tracer
                            .start_scout_with_ram(&source, inputs, domains, Some(image))
                            .map_err(ChunkingError::from)
                    },
                    |_| Ok(()),
                    |assembler, plan| {
                        assert_eq!(plan.index(), 0);
                        let before_index = assembler.index;
                        let before_snap = assembler.snapshot_in;
                        let before_regs = assembler.registers.clone();
                        let before_pc = assembler.entry_pc;
                        let before_ram = assembler.initial_ram.clone();
                        let Err(err) = assembler.assemble_planned(plan, || {}) else {
                            return Err(ChunkingError::Dimension);
                        };
                        match fault {
                            CommitFault::Error => assert!(matches!(err, ChunkingError::Stall)),
                            CommitFault::Panic => assert!(matches!(
                                err,
                                ChunkingError::Prover(BinaryJoltProverError::Scheme(_))
                            )),
                        }
                        assert_eq!(assembler.index, before_index);
                        assert_eq!(assembler.snapshot_in, before_snap);
                        assert_eq!(assembler.registers, before_regs);
                        assert_eq!(assembler.entry_pc, before_pc);
                        assert_eq!(assembler.initial_ram, before_ram);
                        checked_chunk0 = true;
                        Ok(false)
                    },
                )
                .unwrap();
            assert!(result.is_none());
            assert!(checked_chunk0);
        }
    }

    // keep: (b) admitting_cuts gates both deferred relayout predicate and chunk admission
    #[test]
    fn admitting_cuts_gates_deferred_relayout_and_chunk_admission() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let builder = ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
            .unwrap()
            .admitting()
            .admitting_cuts(&[1]);
        let mut seen = Vec::new();
        let exec = builder
            .plan_execution(
                |domains, image| {
                    let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                    tracer
                        .start_scout_with_ram(&source, inputs, domains, Some(image))
                        .map_err(ChunkingError::from)
                },
                |_| Ok(()),
                |assembler, plan| {
                    let index = plan.index();
                    let will_admit = assembler.should_admit_chunk(index);
                    let chunk = assembler.assemble_planned(plan, || {})?;
                    seen.push((index, will_admit, chunk.0.admission.is_some()));
                    Ok(true)
                },
            )
            .unwrap();
        assert!(exec.is_some());
        assert_eq!(seen, [(0, false, false), (1, true, true)]);
    }

    // keep: (b) chunk-0 private pool build failure keeps incoming RAM and assembler state intact
    #[test]
    fn deferred_chunk0_pool_failure_preserves_incoming_ram() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let backend = FaultBackend {
            snapshots: FaultSnapshots(CommitFault::Error),
        };
        let (builder, _sealer) =
            ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                .unwrap()
                .admitting()
                .into_prover_with_backend(&kernels, &backend)
                .unwrap()
                .into_parts();
        let (cutter, mut assembler) = builder.into_scout_stages().unwrap();
        let mut chunk0 = None;
        let planned = cutter
            .plan_execution(
                |domains, image| {
                    let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                    tracer
                        .start_scout_with_ram(&source, inputs, domains, Some(image))
                        .map_err(ChunkingError::from)
                },
                |_| Ok(()),
                |plan| {
                    chunk0 = Some(plan);
                    Ok(false)
                },
            )
            .unwrap();
        assert!(planned.is_none());
        let plan = chunk0.unwrap();
        assert_eq!(plan.index(), 0);
        let before_index = assembler.index;
        let before_snap = assembler.snapshot_in;
        let before_regs = assembler.registers.clone();
        let before_pc = assembler.entry_pc;
        let before_ram = assembler.initial_ram.clone();
        assert_ne!(before_ram.len(), 0);
        let err = assembler
            .assemble_planned_with(
                plan,
                || {},
                |_| {
                    let error = IoError::other("injected ram pool build failure");
                    Err(BinaryJoltProverError::Scheme(Box::new(error)).into())
                },
            )
            .err()
            .unwrap();
        assert!(matches!(
            err,
            ChunkingError::Prover(BinaryJoltProverError::Scheme(_))
        ));
        assert_eq!(assembler.index, before_index);
        assert_eq!(assembler.snapshot_in, before_snap);
        assert_eq!(assembler.registers, before_regs);
        assert_eq!(assembler.entry_pc, before_pc);
        assert_eq!(assembler.initial_ram, before_ram);
    }

    // keep: (b) assembly failure invalidates the assembler so later calls fail with Dimension
    #[test]
    fn failed_assembly_poisons_assembler_for_later_calls() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let scout_chunk0 = || {
            let cutter =
                ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                    .unwrap()
                    .into_scout_cutter()
                    .unwrap();
            let mut chunk0 = None;
            let planned = cutter
                .plan_execution(
                    |domains, image| {
                        let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                        tracer
                            .start_scout_with_ram(&source, inputs, domains, Some(image))
                            .map_err(ChunkingError::from)
                    },
                    |_| Ok(()),
                    |plan| {
                        chunk0 = Some(plan);
                        Ok(false)
                    },
                )
                .unwrap();
            assert!(planned.is_none());
            chunk0.unwrap()
        };
        let backend = FaultBackend {
            snapshots: FaultSnapshots(CommitFault::Error),
        };
        let (builder, _sealer) =
            ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                .unwrap()
                .admitting()
                .into_prover_with_backend(&kernels, &backend)
                .unwrap()
                .into_parts();
        let (_cutter, mut assembler) = builder.into_scout_stages().unwrap();
        let first = scout_chunk0();
        let second = scout_chunk0();
        let third = scout_chunk0();
        let first_err = assembler.assemble_planned(first, || {}).err().unwrap();
        assert!(matches!(first_err, ChunkingError::Stall));
        let second_err = assembler.assemble_planned(second, || {}).err().unwrap();
        assert!(matches!(second_err, ChunkingError::Dimension));
        let skip_err = assembler.skip_planned(third).err().unwrap();
        assert!(matches!(skip_err, ChunkingError::Dimension));
    }

    // keep: (b) build_planned invalidates the assembler when rejecting a resident snapshot
    #[cfg(feature = "test-utils")]
    #[test]
    fn build_planned_resident_snapshot_error_invalidates_assembler() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let backend = OverlapBackend {
            snapshots: OverlapSnapshots {
                fail_cut: None,
                overlap_barrier: None,
                overlap_observed: AtomicBool::new(false),
                commits: AtomicUsize::new(0),
                ingress_runs: AtomicUsize::new(0),
                cancelled: Arc::new(AtomicBool::new(false)),
            },
        };
        let (builder, _sealer) =
            ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                .unwrap()
                .admitting()
                .into_prover_with_backend(&kernels, &backend)
                .unwrap()
                .into_parts();
        let (cutter, mut assembler) = builder.into_scout_stages().unwrap();
        let mut plans = Vec::new();
        let planned = cutter
            .plan_execution(
                |domains, image| {
                    let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                    tracer
                        .start_scout_with_ram(&source, inputs, domains, Some(image))
                        .map_err(ChunkingError::from)
                },
                |_| Ok(()),
                |plan| {
                    plans.push(plan);
                    Ok(true)
                },
            )
            .unwrap();
        assert!(planned.is_some());
        assert_eq!(plans.len(), 2);
        let mut plans = plans.into_iter();
        let first = plans.next().unwrap();
        let second = plans.next().unwrap();
        assert_eq!(first.index(), 0);
        assert_eq!(second.index(), 1);
        let first_err = assembler.build_planned(first).err().unwrap();
        assert!(matches!(first_err, ChunkingError::UnsupportedExecution));
        assert!(assembler.failed);
        assert_eq!(assembler.index, 1);
        assert!(backend.snapshots.cancelled.load(Ordering::Acquire));
        let second_err = assembler.assemble_planned(second, || {}).err().unwrap();
        assert!(matches!(second_err, ChunkingError::Dimension));
    }

    // keep: (b) deferred chunk-0 thread spawn failure returns an error, restores RAM, and poisons the assembler
    #[test]
    fn deferred_chunk0_spawn_failure_returns_error_and_invalidates_assembler() {
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let scout_chunk0 = || {
            let cutter =
                ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                    .unwrap()
                    .into_scout_cutter()
                    .unwrap();
            let mut chunk0 = None;
            let planned = cutter
                .plan_execution(
                    |domains, image| {
                        let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                        tracer
                            .start_scout_with_ram(&source, inputs, domains, Some(image))
                            .map_err(ChunkingError::from)
                    },
                    |_| Ok(()),
                    |plan| {
                        chunk0 = Some(plan);
                        Ok(false)
                    },
                )
                .unwrap();
            assert!(planned.is_none());
            chunk0.unwrap()
        };
        let backend = FaultBackend {
            snapshots: FaultSnapshots(CommitFault::Error),
        };
        let (builder, _sealer) =
            ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                .unwrap()
                .admitting()
                .into_prover_with_backend(&kernels, &backend)
                .unwrap()
                .into_parts();
        let (_cutter, mut assembler) = builder.into_scout_stages().unwrap();
        let before_ram = assembler.initial_ram.clone();
        assert_ne!(before_ram.len(), 0);
        let first = scout_chunk0();
        let second = scout_chunk0();
        let err = assembler
            .assemble_planned_without_deferred_spawn(first, || {})
            .err()
            .unwrap();
        assert!(matches!(
            err,
            ChunkingError::Prover(BinaryJoltProverError::Scheme(_))
        ));
        assert!(assembler.failed);
        assert_eq!(assembler.initial_ram, before_ram);
        let second_err = assembler.assemble_planned(second, || {}).err().unwrap();
        assert!(matches!(second_err, ChunkingError::Dimension));
    }

    // keep: (b) chunk-0 resident snapshot commit stays on the calling thread for audit telemetry
    #[test]
    fn deferred_chunk0_snapshot_commit_runs_on_caller_thread() {
        struct RecordingSnapshots(Mutex<Vec<(u32, ThreadId)>>);
        impl ContinuationSnapshots for RecordingSnapshots {
            fn commit(
                &self,
                image: &[u64],
                used_words: usize,
            ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
                self.commit_for_cut(0, image, used_words)
            }

            fn commit_for_cut(
                &self,
                cut: u32,
                image: &[u64],
                used_words: usize,
            ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
                self.0.lock().unwrap().push((cut, thread::current().id()));
                let inner = Snapshot::commit_extent(image, used_words)?;
                Ok(Box::new(OverlapSnapshot {
                    inner,
                    fail_open: false,
                    worker_entered: None,
                    cancelled: Arc::new(AtomicBool::new(false)),
                }))
            }

            fn columns(
                &self,
                _: SnapshotIdentity,
                _: &[F128],
            ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
                Ok(None)
            }
        }
        struct RecordingBackend {
            snapshots: RecordingSnapshots,
        }
        impl ProvingBackend for RecordingBackend {
            type Oracle<S: BitsCommitmentProver> = S::DispatchState;
            type Resident = ();

            fn from_host_state<S: BitsCommitmentProver>(
                state: S::DispatchState,
            ) -> S::DispatchState {
                state
            }

            fn host_state<S: BitsCommitmentProver>(
                state: S::DispatchState,
            ) -> Result<S::DispatchState, S::DispatchState> {
                Ok(state)
            }

            fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
                Some(&self.snapshots)
            }
        }
        let (prep, stmt, source, mem_cfg) = two_chunk_scout_fixture();
        let params = Default::default();
        let kernels = BinaryJoltBackend::optimized();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let caller = thread::current().id();
        for admit in [false, true] {
            let backend = RecordingBackend {
                snapshots: RecordingSnapshots(Mutex::new(Vec::new())),
            };
            let (mut builder, _sealer) =
                ChunkBuilder::new(&prep, &stmt, TraceExponent::literal::<5>(), None, &params)
                    .unwrap()
                    .into_prover_with_backend(&kernels, &backend)
                    .unwrap()
                    .into_parts();
            if !admit {
                builder = builder.admitting_cuts(&[]);
            }
            let mut checked_chunk0 = false;
            let _ = builder
                .plan_execution(
                    |domains, image| {
                        let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                        tracer
                            .start_scout_with_ram(&source, inputs, domains, Some(image))
                            .map_err(ChunkingError::from)
                    },
                    |_| Ok(()),
                    |assembler, plan| {
                        assert_eq!(plan.index(), 0);
                        let chunk = assembler.assemble_planned(plan, || {})?;
                        assert_eq!(chunk.0.admission.is_some(), admit);
                        checked_chunk0 = true;
                        Ok(false)
                    },
                )
                .unwrap();
            assert!(checked_chunk0);
            assert_eq!(*backend.snapshots.0.lock().unwrap(), [(0, caller)]);
        }
    }
}
