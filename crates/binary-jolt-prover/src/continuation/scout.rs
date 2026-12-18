//! Executable continuation planning and expansion.

#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::{
    any::Any,
    collections::VecDeque,
    env,
    io::Error as IoError,
    mem,
    num::NonZeroUsize,
    ops::Range,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, sync_channel, Receiver, Sender, SyncSender, TryRecvError},
        Arc, Condvar, Mutex, PoisonError,
    },
    thread::{self, available_parallelism, Builder, JoinHandle},
    time::Instant,
};

use binary_jolt_arith::{
    integer::MOpcode,
    straddle::{Pair, StraddleCycle},
    Bytecode, CycleFacts, Variant, WORD_BYTES,
};
use binary_jolt_isa::{PortWords, SecondWord, SourceTraceRow};
use binary_jolt_pcs::{release_large_slabs, snapshot::Snapshot};
use binary_jolt_tracer::segment::{
    Checkpoint, Fragment, FragmentExpander, PortRecord, RecordDomains, ReplayCursor, Scout,
    Segment, SegmentData, SegmentStart,
};
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    public::bytecode::HaltSuccessor,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, FamilyDescriptor, Statement, TraceExponent},
    whir::WhirBits,
};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_program::execution::ExecutionDimensions;
use rayon::{
    prelude::{ParallelIterator, ParallelSliceMut},
    ThreadPool, ThreadPoolBuilder,
};
use tracing::{info_span, span::EnteredSpan};

use super::{
    budget::{ChunkCensus, DeferredSegment, JointBudget, RecordBudget, RecordClasses},
    capacity::{CapacityPolicy, CapacityProfile},
    check_execution_header,
    cut::{CutterBatchSnapshot, PortRam},
    legality::chunk_role,
    placeholder_snapshot_identity,
    port_events::PortEvent,
    resources, set_statement_snapshot_out, AssembledChunk, BuiltChunk, ChunkAssembler,
    ChunkBuilder, ChunkCaps, ChunkCutter, ChunkEnd, ChunkingError, CutChunk, EdgeQuery, PlannedCut,
    RecycledChunkBuffers, ResidentSnapshot, SealSnapshot,
};
use crate::{
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    key::StaticBytecode,
    plane::BinaryJoltWitness,
    prover::{advice::AdviceReplay, ProverPreprocessing, WitnessAdmission},
};
#[cfg(feature = "test-utils")]
pub(crate) use expand::expand_table_caches_empty;
use expand::{
    Chunk0StreamConfig, Chunk0StreamExpander, ExpandTableCache, Expansion, PendingPreExpandedChunk,
    STREAM_BATCH_SEGMENTS,
};

mod expand;
mod forward;
mod image;
use image::Image;
#[cfg(feature = "test-utils")]
mod fixture;
#[expect(
    dead_code,
    reason = "the strict planner is private until the resident stream consumes its receipts"
)]
pub(in crate::continuation) mod metadata;

pub struct ScoutCutter<'a, S: BitsCommitmentProver> {
    cutter: ChunkCutter<'a, S>,
    bytecode: &'a Bytecode,
    panic: bool,
    initial_ram: Vec<(u64, u64)>,
    stream_chunk0: bool,
    warm_teardown: bool,
    cancel: Option<Arc<AtomicBool>>,
    #[cfg(test)]
    probe_test_hook: Option<ProbeTestHook>,
}

pub struct ScoutedExecution {
    pub device: JoltDevice,
    pub dimensions: ExecutionDimensions,
    pub straddles: u64,
}

/// Per-chunk phase timings captured on the scout thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScoutTimings {
    pub cut_state_ms: f64,
    pub next_seg_ms: f64,
    pub try_seg_ms: f64,
    pub boundary_ms: f64,
    pub publish_ms: f64,
    pub stream_ms: f64,
    pub segments: usize,
    pub boundary_replays: usize,
}

#[derive(Clone, Copy, Default)]
struct SlabCounts {
    tape: usize,
    checkpoints: usize,
    ports: usize,
    post_words: usize,
    record_counts: usize,
}

impl SlabCounts {
    fn of(data: &SegmentData) -> Self {
        Self {
            tape: data.tape.len(),
            checkpoints: data.checkpoints.len(),
            ports: data.ports.len(),
            post_words: data.post_words.len(),
            record_counts: data.record_counts.len(),
        }
    }

    fn add(&mut self, data: &SegmentData) {
        self.tape = self.tape.saturating_add(data.tape.len());
        self.checkpoints = self.checkpoints.saturating_add(data.checkpoints.len());
        self.ports = self.ports.saturating_add(data.ports.len());
        self.post_words = self.post_words.saturating_add(data.post_words.len());
        self.record_counts = self.record_counts.saturating_add(data.record_counts.len());
    }

    fn reserve_on(self, scout: &mut Scout) {
        let pad = |n: usize| n.saturating_add(n / 8);
        scout.reserve_slab(
            pad(self.tape),
            self.checkpoints.saturating_add(4),
            pad(self.ports),
            pad(self.post_words),
            pad(self.record_counts),
        );
    }
}

pub struct PlannedChunk {
    cut: CutChunk,
    start: Checkpoint,
    end: Checkpoint,
    ram: Option<ChunkRam>,
    expander: FragmentExpander,
    expand_cache: Arc<ExpandTableCache>,
    fragments: Vec<PlannedFragment>,
    fragment_record_offsets: Vec<u64>,
    data: SegmentData,
    slab_recycle: Option<SyncSender<SegmentData>>,
    classes: RecordClasses,
    log_K_ram: u8,
    boundary_replays: usize,
    preexpanded: Option<PendingPreExpandedChunk>,
    timings: ScoutTimings,
}

enum ChunkRam {
    Boundary(Image),
    Terminal(Box<Scout>),
}

pub struct SkippedChunk {
    pub(super) statement: Statement,
    pub(super) snapshot: Option<SealSnapshot>,
}

struct PlannedFragment {
    data: Option<Arc<SegmentData>>,
    split: Option<Box<[ReplayCursor; 2]>>,
    entry: u64,
    exit: u64,
    ports: Range<u64>,
    output_offset: usize,
}

impl PlannedChunk {
    /// Capacities selected for this edge, including a fallback to the run profile.
    pub fn declared_profile(&self) -> Option<&CapacityProfile> {
        self.cut.sizing.as_ref()?.declared.as_ref()
    }

    pub fn index(&self) -> usize {
        self.cut.index
    }

    pub fn admitted_rows(&self) -> usize {
        self.cut.admitted_rows()
    }

    /// Counts executed M records in `MOpcode::ALL` order, before padding.
    pub fn m_record_counts(&self) -> Result<[usize; MOpcode::ALL.len()], ChunkingError> {
        Ok(self.classes.offsets(&self.cut.record_counts)?.m)
    }

    /// The canonical outgoing snapshot exponent for a nonterminal cut.
    pub fn snapshot_out_log_words(&self) -> Result<Option<u8>, ChunkingError> {
        let Some(ChunkRam::Boundary(ram)) = self.ram.as_ref() else {
            return Ok(None);
        };
        let end = ram.nonzero_extent();
        Ok(Some(Snapshot::word_exponent_for_extent(end)?))
    }

    /// The admitted family placement, including retained trace geometry and M records.
    pub fn family_descriptor<S: BitsCommitmentProver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
    ) -> Result<FamilyDescriptor, ChunkingError> {
        let census = self.cut.census.as_ref().ok_or(ChunkingError::Dimension)?;
        let verifier = preprocessing.verifier();
        if let Some(profile) = self.declared_profile() {
            let records = census
                .calls
                .declare(
                    &census.m,
                    &census.bigint,
                    &census.straddles,
                    &CapacityPolicy::Profile(profile.clone()),
                )
                .map_err(|_| ChunkingError::Dimension)?;
            let admitted = CheckedInputs::of_record_header(
                verifier,
                statement,
                log_T,
                self.log_K_ram,
                records,
                self.end.pc,
                verifier
                    .admission()
                    .selected_row()
                    .requires_advice_envelope(),
            )?;
            return Ok(admitted.families().clone());
        }
        let checked =
            check_execution_header(preprocessing, statement, log_T, self.log_K_ram, self.end.pc)?;
        super::fit::checked_families(
            self.index(),
            self.geometry().role,
            verifier
                .registration()
                .map_err(BinaryJoltVerifierError::from)?,
            &checked,
            Some(census),
        )
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self.cut.ending, ChunkEnd::Terminal(_))
    }

    pub fn boundary_replays(&self) -> usize {
        self.boundary_replays
    }

    pub const fn scout_timings(&self) -> ScoutTimings {
        self.timings
    }

    pub fn geometry(&self) -> PlannedCut {
        let role = chunk_role(self.index(), self.is_terminal());
        PlannedCut {
            end: self.end.row,
            role,
            log_K_ram: self.log_K_ram,
        }
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    fn prepare_scout(&mut self) -> Result<(), ChunkingError> {
        if self.cut.caps.is_none() {
            self.cut.caps = Some(Box::new(self.capped(ChunkCaps::default())?));
        }
        if self.cut.budget.is_none() {
            let bytecode = self.assembly.preprocessing.bytecode();
            let caps = self.cut.caps.as_mut().ok_or(ChunkingError::Dimension)?;
            if caps.tally.is_none() {
                caps.tally = Some(
                    RecordBudget::unlimited(bytecode.rows(), bytecode.configuration().xbigint())
                        .map_err(BinaryJoltVerifierError::from)?,
                );
            }
        }
        Ok(())
    }

    /// Moves the builder's initial RAM directly into a scout cutter without
    /// cloning when the caller discards the assembler.
    pub fn into_scout_cutter(mut self) -> Result<ScoutCutter<'a, S>, ChunkingError> {
        self.prepare_scout()?;
        let cutter = self.cut.start_scouting()?;
        Ok(ScoutCutter {
            cutter,
            bytecode: self.assembly.preprocessing.bytecode(),
            panic: self.assembly.statement.device.panic,
            initial_ram: self.assembly.initial_ram,
            stream_chunk0: false,
            warm_teardown: false,
            cancel: None,
            #[cfg(test)]
            probe_test_hook: None,
        })
    }

    pub fn into_scout_stages(
        mut self,
    ) -> Result<(ScoutCutter<'a, S>, ChunkAssembler<'a, S>), ChunkingError> {
        self.prepare_scout()?;
        let cutter = self.cut.start_scouting()?;
        let scout = ScoutCutter {
            cutter,
            bytecode: self.assembly.preprocessing.bytecode(),
            panic: self.assembly.statement.device.panic,
            initial_ram: self.assembly.initial_ram.clone(),
            stream_chunk0: false,
            warm_teardown: false,
            cancel: None,
            #[cfg(test)]
            probe_test_hook: None,
        };
        Ok((scout, self.assembly))
    }

    /// Plans cuts from one execution. Returning false stops after the current cut.
    pub fn plan_execution<E>(
        self,
        start: impl FnOnce(RecordDomains, &[(u64, u64)]) -> Result<Scout, E>,
        check_halt: impl FnOnce(&Scout) -> Result<(), E>,
        mut consume: impl FnMut(&mut ChunkAssembler<'a, S>, PlannedChunk) -> Result<bool, E>,
    ) -> Result<Option<ScoutedExecution>, E>
    where
        E: From<ChunkingError>,
    {
        let (cutter, mut assembler) = self.into_scout_stages()?;
        cutter.plan_execution(start, check_halt, |plan| consume(&mut assembler, plan))
    }
}

impl<S: BitsCommitmentProver> ScoutCutter<'_, S> {
    /// Returns the exact classifications needed to precompile this run's native scout.
    pub fn record_domains(&self) -> Result<RecordDomains, ChunkingError> {
        self.cutter.record_domains()
    }

    /// Expands chunk-0 segments incrementally on idle Rayon workers while the
    /// scout runs on the calling thread.
    #[must_use]
    pub fn with_chunk0_streaming(mut self) -> Self {
        self.stream_chunk0 = true;
        self
    }

    /// Stops scouting between segments once `cancel` is observed true.
    #[must_use]
    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Enables warm-runner teardown leases and panic fault reporting on helper joins.
    #[must_use]
    pub fn with_warm_teardown(mut self) -> Self {
        self.warm_teardown = true;
        self
    }

    #[cfg(test)]
    fn with_probe_test_hook(mut self, threads: usize, panic_jobs: usize) -> Self {
        self.probe_test_hook = Some(ProbeTestHook {
            threads,
            panic_jobs: Arc::new(AtomicUsize::new(panic_jobs)),
        });
        self
    }

    /// Runs the scout on the calling thread and delivers completed plans in order.
    pub fn plan_execution<E>(
        mut self,
        start: impl FnOnce(RecordDomains, &[(u64, u64)]) -> Result<Scout, E>,
        check_halt: impl FnOnce(&Scout) -> Result<(), E>,
        mut consume: impl FnMut(PlannedChunk) -> Result<bool, E>,
    ) -> Result<Option<ScoutedExecution>, E>
    where
        E: From<ChunkingError>,
    {
        let domains = self.record_domains()?;
        let count = domains.count();
        let mut scout = start(domains, &mem::take(&mut self.initial_ram))?;
        if self.cutter.has_run_profile() {
            return self.forward(scout, check_halt, consume, count);
        }
        let classes = self
            .cutter
            .record_budget()
            .ok_or(ChunkingError::Dimension)?
            .classes();
        let (slab_tx, slab_rx) = sync_channel::<SegmentData>(2);
        let cut_state_started = Instant::now();
        let start_checkpoint = scout.cut_state().checkpoint;
        let mut timings = ScoutTimings {
            cut_state_ms: cut_state_started.elapsed().as_secs_f64() * 1e3,
            ..ScoutTimings::default()
        };
        let mut plan = ExecutionPlan {
            expander: scout.expander(),
            expand_cache: Arc::new(ExpandTableCache::default()),
            start: start_checkpoint,
            fragments: Vec::new(),
            fragment_record_offsets: Vec::new(),
            boundary_replays: 0,
            counts: vec![0; count],
            classes,
            slab_recycle: Some(slab_tx.clone()),
        };
        let disable_chunk0_stream =
            env::var_os("BINARY_JOLT_DISABLE_CHUNK0_STREAM").is_some_and(|value| value == "1");
        let mut chunk0_expander = (self.stream_chunk0
            && !disable_chunk0_stream
            && self.cutter.index == 0
            && plan.start.row == 0)
            .then(|| {
                Chunk0StreamExpander::new(Box::new(Chunk0StreamConfig {
                    bytecode: self.cutter.preprocessing.shared_bytecode().clone(),
                    io: self.cutter.statement.device.memory_layout.clone(),
                    cycles: self.cutter.cycles,
                    log_K_bytecode: self.bytecode.log_K(),
                    lowest_address: self.bytecode.lowest_address(),
                    configuration: self.bytecode.configuration(),
                    classes,
                    stride: count,
                    expander: plan.expander.clone(),
                    expand_cache: Arc::clone(&plan.expand_cache),
                    slab_recycle: Some(slab_tx),
                    verifier: S::probe_verifier(self.cutter.preprocessing.verifier()),
                    genesis: Box::new(self.cutter.statement.clone()),
                    log_T: self.cutter.log_T,
                    warm_teardown: self.warm_teardown,
                }))
            });
        if chunk0_expander.is_some() {
            scout.reserve_slab(
                STREAM_BATCH_SEGMENTS.saturating_mul(512),
                STREAM_BATCH_SEGMENTS.saturating_add(4),
                256,
                512,
                STREAM_BATCH_SEGMENTS.saturating_mul(count),
            );
        }
        let mut chunk0_highest_word = 0_u64;
        let mut chunk_slab = SlabCounts::default();
        let mut straddles = 0;
        let mut probe_pool = ScoutProbePool::new::<S>(
            self.cutter.preprocessing.verifier(),
            &plan.expander,
            self.cutter.preprocessing.shared_bytecode(),
            &self.cutter.statement.device.memory_layout,
            self.warm_teardown,
            #[cfg(test)]
            self.probe_test_hook.as_ref(),
        );
        let mut probe_error: Option<ChunkingError> = None;
        let mut pending_batch: Option<PendingBatch> = None;
        let mut chunk_span =
            Some(info_span!("continuation.scout_chunk", chunk = self.cutter.index).entered());
        // Resolve earlier speculative cuts before reporting a later segment error.
        let segment_result = loop {
            if self
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                if let Some(pool) = probe_pool.take() {
                    pool.shutdown()?;
                }
                return Ok(None);
            }
            let seg_started = Instant::now();
            let next_segment = scout.next_segment();
            timings.next_seg_ms += seg_started.elapsed().as_secs_f64() * 1e3;
            let segment = match next_segment {
                Ok(Some(segment)) => segment,
                Ok(None) => break Ok(()),
                Err(error) => break Err(error),
            };
            let seg_start = scout.segment_start();
            timings.segments += 1;
            straddles += segment.census.straddles;
            let census = &segment.census;
            if self.cutter.index == 0 {
                chunk0_highest_word = chunk0_highest_word.max(census.highest_word);
            }
            let from =
                usize::try_from(census.record_start).map_err(|_| ChunkingError::Dimension)?;
            let entry_row = scout.data().checkpoints[segment.entry as usize].row;
            let to = from.checked_add(count).ok_or(ChunkingError::Dimension)?;

            if probe_pool.is_some()
                && scout.pending_refusal().is_none()
                && self.cutter.can_defer_joint_checks()
            {
                let try_started = Instant::now();
                let mut rejected_batch: Option<PendingBatch> = None;
                let mut pool_failed = false;
                let mut deferred_handled = false;
                if let Some(pool) = probe_pool.as_mut() {
                    if pending_batch
                        .as_ref()
                        .is_some_and(|batch| batch.segments.len() >= MAX_PENDING_SEGMENTS)
                    {
                        match pool.drain_blocking() {
                            DrainStatus::Admitted => {
                                pending_batch = None;
                                scout.set_retain_undo(false);
                            }
                            status @ (DrainStatus::Rejected | DrainStatus::WorkerFailed) => {
                                pool_failed = status == DrainStatus::WorkerFailed;
                                let mut batch =
                                    pending_batch.take().ok_or(ChunkingError::Dimension)?;
                                let start = seg_start.ok_or(ChunkingError::Dimension)?;
                                batch.segments.push((segment, start));
                                rejected_batch = Some(batch);
                            }
                        }
                    }
                    if rejected_batch.is_none() {
                        let added = scout
                            .data()
                            .record_counts
                            .get(from..to)
                            .ok_or(ChunkingError::Dimension)?;
                        match self.cutter.classify_deferred_segment(census, added) {
                            DeferredSegment::FastAccepted => {
                                if let Some(batch) = pending_batch.as_mut() {
                                    let start = seg_start.ok_or(ChunkingError::Dimension)?;
                                    batch.segments.push((segment, start));
                                }
                                plan.add_fragment(&segment, entry_row, None, added)?;
                                if pending_batch.is_some()
                                    && ((timings.segments & POLL_PENDING_MASK) == 0
                                        || (self.cutter.index == 0
                                            && plan.fragments.len() >= STREAM_BATCH_SEGMENTS))
                                {
                                    pool.poll_nonblocking();
                                    if pool.worker_failed || pool.rejected {
                                        pool_failed =
                                            pool.drain_blocking() == DrainStatus::WorkerFailed;
                                        rejected_batch = pending_batch.take();
                                    } else if pool.is_idle() {
                                        pending_batch = None;
                                        scout.set_retain_undo(false);
                                        scout.clear_undo();
                                    }
                                }
                                deferred_handled = rejected_batch.is_none();
                            }
                            DeferredSegment::NeedProbes {
                                joint,
                                probes,
                                m_added,
                            } => {
                                let start = seg_start.ok_or(ChunkingError::Dimension)?;
                                if pending_batch.is_none() {
                                    pending_batch =
                                        Some(PendingBatch::capture(&self.cutter, &plan));
                                }
                                if let Some(batch) = pending_batch.as_mut() {
                                    batch.segments.push((segment, start));
                                }
                                if !self.cutter.commit_deferred_segment(census, added, m_added) {
                                    return Err(ChunkingError::Dimension.into());
                                }
                                plan.add_fragment(&segment, entry_row, None, added)?;
                                scout.set_retain_undo(true);
                                pool.submit_probes(joint, probes);
                                deferred_handled = true;
                            }
                            DeferredSegment::NeedReplay { state, m_added } => {
                                let start = seg_start.ok_or(ChunkingError::Dimension)?;
                                let job =
                                    build_replay_job(&segment, scout.data(), entry_row, state)?;
                                if pending_batch.is_none() {
                                    pending_batch =
                                        Some(PendingBatch::capture(&self.cutter, &plan));
                                }
                                if let Some(batch) = pending_batch.as_mut() {
                                    batch.segments.push((segment, start));
                                }
                                if !self.cutter.commit_deferred_segment(census, added, m_added) {
                                    return Err(ChunkingError::Dimension.into());
                                }
                                plan.add_fragment(&segment, entry_row, None, added)?;
                                scout.set_retain_undo(true);
                                pool.submit_replay(job);
                                deferred_handled = true;
                            }
                            DeferredSegment::SyncRequired => {
                                if pending_batch.is_some() {
                                    match pool.drain_blocking() {
                                        DrainStatus::Admitted => {
                                            // Keep `undo` intact for `segment`'s synchronous cut;
                                            // stop retaining for subsequent segments.
                                            pending_batch = None;
                                            scout.set_retain_undo(false);
                                        }
                                        status @ (DrainStatus::Rejected
                                        | DrainStatus::WorkerFailed) => {
                                            pool_failed = status == DrainStatus::WorkerFailed;
                                            let mut batch = pending_batch
                                                .take()
                                                .ok_or(ChunkingError::Dimension)?;
                                            let start =
                                                seg_start.ok_or(ChunkingError::Dimension)?;
                                            batch.segments.push((segment, start));
                                            rejected_batch = Some(batch);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if pool_failed {
                    shutdown_failed_pool(&mut probe_pool, &mut probe_error);
                }
                timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
                if let Some(batch) = rejected_batch {
                    let keep_going = self.replay_rejected_batch(
                        batch,
                        count,
                        false,
                        &mut scout,
                        &mut plan,
                        &mut chunk0_expander,
                        &slab_rx,
                        &mut chunk_slab,
                        &mut timings,
                        &mut chunk_span,
                        &mut consume,
                    )?;
                    if let Some(err) = probe_error.take() {
                        return Err(err.into());
                    }
                    if !keep_going {
                        if let Some(pool) = probe_pool.take() {
                            pool.shutdown()?;
                        }
                        return Ok(None);
                    }
                    continue;
                }
                if deferred_handled {
                    if pending_batch.is_none()
                        && self.cutter.index == 0
                        && plan.fragments.len() >= STREAM_BATCH_SEGMENTS
                    {
                        if let Some(expander) = chunk0_expander.as_mut() {
                            let ram = self
                                .cutter
                                .current_log_K_ram()
                                .unwrap_or(0)
                                .max(chunk0_highest_word.bit_width() as u8);
                            if expander.is_active() || expander.can_start(ram) {
                                let stream_started = Instant::now();
                                let end_row = usize::try_from(
                                    scout
                                        .checkpoint()
                                        .row
                                        .checked_sub(plan.start.row)
                                        .ok_or(ChunkingError::Dimension)?,
                                )
                                .map_err(|_| ChunkingError::Dimension)?;
                                let end_offsets = plan.classes.offsets(&plan.counts)?;
                                let slab = Arc::new(
                                    scout.take_segment_slab_reusing(slab_rx.try_recv().ok()),
                                );
                                let batch_slab = SlabCounts::of(&slab);
                                chunk_slab.add(&slab);
                                batch_slab.reserve_on(&mut scout);
                                let fragments = mem::take(&mut plan.fragments);
                                let offsets = mem::take(&mut plan.fragment_record_offsets);
                                expander.push_batch(
                                    fragments,
                                    offsets,
                                    slab,
                                    end_row,
                                    &end_offsets,
                                    ram,
                                    self.cutter.current_census(),
                                )?;
                                timings.stream_ms += stream_started.elapsed().as_secs_f64() * 1e3;
                            }
                        }
                    }
                    continue;
                }
            } else if pending_batch.is_some() {
                let try_started = Instant::now();
                let status = probe_pool.as_mut().map(ScoutProbePool::drain_blocking);
                timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
                if let Some(status) = status {
                    match status {
                        DrainStatus::Admitted => {
                            pending_batch = None;
                            scout.set_retain_undo(false);
                        }
                        DrainStatus::Rejected | DrainStatus::WorkerFailed => {
                            if status == DrainStatus::WorkerFailed {
                                shutdown_failed_pool(&mut probe_pool, &mut probe_error);
                            }
                            let mut batch = pending_batch.take().ok_or(ChunkingError::Dimension)?;
                            let start = seg_start.ok_or(ChunkingError::Dimension)?;
                            batch.segments.push((segment, start));
                            let last_has_refusal = scout.pending_refusal().is_some();
                            let keep_going = self.replay_rejected_batch(
                                batch,
                                count,
                                last_has_refusal,
                                &mut scout,
                                &mut plan,
                                &mut chunk0_expander,
                                &slab_rx,
                                &mut chunk_slab,
                                &mut timings,
                                &mut chunk_span,
                                &mut consume,
                            )?;
                            if let Some(err) = probe_error.take() {
                                return Err(err.into());
                            }
                            if !keep_going {
                                if let Some(pool) = probe_pool.take() {
                                    pool.shutdown()?;
                                }
                                return Ok(None);
                            }
                            continue;
                        }
                    }
                }
            }

            let added = scout
                .data()
                .record_counts
                .get(from..to)
                .ok_or(ChunkingError::Dimension)?;
            let try_started = Instant::now();
            if scout.pending_refusal().is_none() && self.cutter.try_segment(census, added) {
                plan.add_fragment(&segment, entry_row, None, added)?;
                timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
                if self.cutter.index == 0 && plan.fragments.len() >= STREAM_BATCH_SEGMENTS {
                    if let Some(expander) = chunk0_expander.as_mut() {
                        let ram = self
                            .cutter
                            .current_log_K_ram()
                            .unwrap_or(0)
                            .max(chunk0_highest_word.bit_width() as u8);
                        if expander.is_active() || expander.can_start(ram) {
                            let stream_started = Instant::now();
                            let end_row = usize::try_from(
                                scout
                                    .checkpoint()
                                    .row
                                    .checked_sub(plan.start.row)
                                    .ok_or(ChunkingError::Dimension)?,
                            )
                            .map_err(|_| ChunkingError::Dimension)?;
                            let end_offsets = plan.classes.offsets(&plan.counts)?;
                            let slab =
                                Arc::new(scout.take_segment_slab_reusing(slab_rx.try_recv().ok()));
                            let batch_slab = SlabCounts::of(&slab);
                            chunk_slab.add(&slab);
                            batch_slab.reserve_on(&mut scout);
                            let fragments = mem::take(&mut plan.fragments);
                            let offsets = mem::take(&mut plan.fragment_record_offsets);
                            expander.push_batch(
                                fragments,
                                offsets,
                                slab,
                                end_row,
                                &end_offsets,
                                ram,
                                self.cutter.current_census(),
                            )?;
                            timings.stream_ms += stream_started.elapsed().as_secs_f64() * 1e3;
                        }
                    }
                }
                continue;
            }
            timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;

            let cut_span = info_span!("trace.cut", chunk = self.cutter.index).entered();
            let boundary_started = Instant::now();
            let mut cuts = Vec::new();
            let mut cycle = usize::try_from(entry_row).map_err(|_| ChunkingError::Dimension)?;
            let mut chunk_start = plan.start.row;
            plan.boundary_replays += 1;
            timings.boundary_replays += 1;
            let replayed = scout
                .replay_boundary(&segment, |row, replay| {
                    let (fact, straddle) = lower(self.bytecode, cycle, &row.row, row.second_word)?;
                    cycle += 1;
                    let event = row.port.map(PortEvent::Call).or(straddle);
                    if let Some(mut cut) = self.cutter.push_source(fact, event.as_ref())? {
                        let end = u64::try_from(cut.admitted_rows())
                            .ok()
                            .and_then(|rows| chunk_start.checked_add(rows))
                            .ok_or(ChunkingError::Dimension)?;
                        chunk_start = end;
                        let end = replay.cut_at(end)?;
                        let successor = mem::replace(&mut cut.successor, Ok(()));
                        cuts.push((cut, end));
                        successor?;
                    }
                    Ok::<_, ChunkingError>(())
                })
                .map_err(ChunkingError::from)?;
            timings.boundary_ms += boundary_started.elapsed().as_secs_f64() * 1e3;
            if cuts.is_empty() {
                drop(cut_span);
                replayed?;
                let counts = scout
                    .data()
                    .record_counts
                    .get(from..)
                    .ok_or(ChunkingError::Dimension)?;
                plan.add_fragment(&segment, entry_row, None, counts)?;
                if self.cutter.index == 0
                    && scout.pending_refusal().is_none()
                    && plan.fragments.len() >= STREAM_BATCH_SEGMENTS
                {
                    if let Some(expander) = chunk0_expander.as_mut() {
                        let ram = self
                            .cutter
                            .current_log_K_ram()
                            .unwrap_or(0)
                            .max(chunk0_highest_word.bit_width() as u8);
                        if expander.is_active() || expander.can_start(ram) {
                            let stream_started = Instant::now();
                            let end_row = usize::try_from(
                                scout
                                    .checkpoint()
                                    .row
                                    .checked_sub(plan.start.row)
                                    .ok_or(ChunkingError::Dimension)?,
                            )
                            .map_err(|_| ChunkingError::Dimension)?;
                            let end_offsets = plan.classes.offsets(&plan.counts)?;
                            let slab =
                                Arc::new(scout.take_segment_slab_reusing(slab_rx.try_recv().ok()));
                            let batch_slab = SlabCounts::of(&slab);
                            chunk_slab.add(&slab);
                            batch_slab.reserve_on(&mut scout);
                            let fragments = mem::take(&mut plan.fragments);
                            let offsets = mem::take(&mut plan.fragment_record_offsets);
                            expander.push_batch(
                                fragments,
                                offsets,
                                slab,
                                end_row,
                                &end_offsets,
                                ram,
                                self.cutter.current_census(),
                            )?;
                            timings.stream_ms += stream_started.elapsed().as_secs_f64() * 1e3;
                        }
                    }
                }
                continue;
            }
            let (last_chunk_slab, tail, remainder, remaining_records) = {
                let publish_started = Instant::now();
                let (mut data, mut versions) =
                    scout.take_boundary_data_reusing(slab_rx.try_recv().ok());
                chunk_slab.add(&data);
                let (mut tail, mut remainder) = split_last_segment(&mut data, segment)?;
                let first_cut = tail.checkpoints.len() as u64;
                tail.checkpoints
                    .extend(cuts.iter().map(|(_, end)| *end.checkpoint()));
                let mut remaining_records = tail.record_counts.clone();
                let tail = Arc::new(tail);
                timings.publish_ms += publish_started.elapsed().as_secs_f64() * 1e3;
                drop(cut_span);
                drop(chunk_span.take());
                let last_chunk_slab = mem::take(&mut chunk_slab);
                for ((cut, end), exit) in cuts.into_iter().zip(first_cut..) {
                    let entry_row = tail.checkpoints[remainder.entry as usize].row;
                    let port_end = end
                        .port_cursor()
                        .checked_sub(segment.port_start)
                        .ok_or(ChunkingError::Dimension)?;
                    if end.checkpoint().row > entry_row {
                        let added: Vec<_> = cut
                            .record_counts
                            .iter()
                            .zip(&plan.counts)
                            .map(|(total, prefix)| {
                                total.checked_sub(*prefix).ok_or(ChunkingError::Dimension)
                            })
                            .collect::<Result<_, _>>()?;
                        for (remaining, added) in remaining_records.iter_mut().zip(&added) {
                            *remaining = remaining
                                .checked_sub(*added)
                                .ok_or(ChunkingError::Dimension)?;
                        }
                        let fragment = Segment {
                            exit,
                            port_end,
                            ..remainder
                        };
                        plan.add_fragment(&fragment, entry_row, Some(&tail), &added)?;
                    }
                    remainder.entry = exit;
                    remainder.port_start = port_end;
                    let pub_cut_started = Instant::now();
                    let end = info_span!("trace.cut.publish", chunk = cut.index)
                        .in_scope(|| versions.publish(&end, &tail.tape))
                        .map_err(ChunkingError::from)?;
                    let ram = ChunkRam::Boundary(Image::new(end.ram)?);
                    let cut_data = mem::take(&mut data);
                    timings.publish_ms += pub_cut_started.elapsed().as_secs_f64() * 1e3;
                    let stream_finish_started = Instant::now();
                    let (chunk_data, preexpanded) = finish_chunk0_stream(
                        &mut chunk0_expander,
                        &mut plan,
                        &cut,
                        &end.checkpoint,
                        cut_data,
                    )?;
                    timings.stream_ms += stream_finish_started.elapsed().as_secs_f64() * 1e3;
                    let chunk_timings = mem::take(&mut timings);
                    if !consume(plan.cut_with_preexpanded(
                        cut,
                        &end.checkpoint,
                        ram,
                        chunk_data,
                        preexpanded,
                        chunk_timings,
                    )?)? {
                        if let Some(pool) = probe_pool.take() {
                            pool.shutdown()?;
                        }
                        return Ok(None);
                    }
                }
                (last_chunk_slab, tail, remainder, remaining_records)
            };
            last_chunk_slab.reserve_on(&mut scout);
            replayed?;
            chunk_span =
                Some(info_span!("continuation.scout_chunk", chunk = self.cutter.index).entered());
            if remainder.entry != remainder.exit
                && tail.checkpoints[remainder.entry as usize].row
                    < tail.checkpoints[remainder.exit as usize].row
            {
                plan.add_fragment(
                    &remainder,
                    tail.checkpoints[remainder.entry as usize].row,
                    Some(&tail),
                    &remaining_records,
                )?;
            }
        };
        if let (Some(pool), Some(batch)) = (probe_pool.as_mut(), pending_batch) {
            let try_started = Instant::now();
            let status = pool.drain_blocking();
            timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
            match status {
                DrainStatus::Admitted => {
                    scout.set_retain_undo(false);
                    scout.clear_undo();
                }
                DrainStatus::Rejected | DrainStatus::WorkerFailed => {
                    if status == DrainStatus::WorkerFailed {
                        shutdown_failed_pool(&mut probe_pool, &mut probe_error);
                    }
                    let keep_going = self.replay_rejected_batch(
                        batch,
                        count,
                        false,
                        &mut scout,
                        &mut plan,
                        &mut chunk0_expander,
                        &slab_rx,
                        &mut chunk_slab,
                        &mut timings,
                        &mut chunk_span,
                        &mut consume,
                    )?;
                    if let Some(err) = probe_error {
                        return Err(err.into());
                    }
                    if !keep_going {
                        if let Some(pool) = probe_pool {
                            pool.shutdown()?;
                        }
                        return Ok(None);
                    }
                }
            }
        }
        if let Some(pool) = probe_pool {
            pool.shutdown()?;
        }
        segment_result.map_err(ChunkingError::from)?;
        drop(chunk_span);
        check_halt(&scout)?;
        let finish = info_span!("continuation.block.pre.scout_finish").entered();
        let publish_started = Instant::now();
        let final_pc = scout.checkpoint().pc;
        if !HaltSuccessor::ends_at(self.bytecode, final_pc, self.panic) {
            return Err(ChunkingError::Stall.into());
        }
        let cut = self.cutter.finish_source()?;
        let end = scout.checkpoint();
        let dimensions = scout.dimensions();
        let device = scout.device().clone();
        let data = scout.take_data();
        timings.publish_ms += publish_started.elapsed().as_secs_f64() * 1e3;
        drop(finish);
        let stream_started = Instant::now();
        let (chunk_data, preexpanded) =
            finish_chunk0_stream(&mut chunk0_expander, &mut plan, &cut, &end, data)?;
        timings.stream_ms += stream_started.elapsed().as_secs_f64() * 1e3;
        let chunk_timings = mem::take(&mut timings);
        if !consume(plan.cut_with_preexpanded(
            cut,
            &end,
            ChunkRam::Terminal(Box::new(scout)),
            chunk_data,
            preexpanded,
            chunk_timings,
        )?)? {
            return Ok(None);
        }
        Ok(Some(ScoutedExecution {
            device,
            dimensions,
            straddles,
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "replays a rejected speculative batch with full cut publication state"
    )]
    fn replay_rejected_batch<E>(
        &mut self,
        batch: PendingBatch,
        count: usize,
        last_has_refusal: bool,
        scout: &mut Scout,
        plan: &mut ExecutionPlan,
        chunk0_expander: &mut Option<Chunk0StreamExpander>,
        slab_rx: &Receiver<SegmentData>,
        chunk_slab: &mut SlabCounts,
        timings: &mut ScoutTimings,
        chunk_span: &mut Option<EnteredSpan>,
        consume: &mut impl FnMut(PlannedChunk) -> Result<bool, E>,
    ) -> Result<bool, E>
    where
        E: From<ChunkingError>,
    {
        self.cutter.restore_batch_snapshot(batch.cutter);
        plan.counts = batch.counts;
        plan.fragments.truncate(batch.fragments_len);
        plan.fragment_record_offsets.truncate(batch.offsets_len);
        let slab_port_origin = scout.port_origin();
        let slab_post_origin = scout.post_origin();
        let batch_end_cursor = scout.cursor();
        scout.set_retain_undo(false);
        let keep_going = {
            let (data, mut versions) = scout.take_boundary_data_reusing(slab_rx.try_recv().ok());
            chunk_slab.add(&data);
            let slab = Arc::new(data);
            for fragment in &mut plan.fragments {
                if fragment.data.is_none() {
                    fragment.data = Some(Arc::clone(&slab));
                }
            }
            let mut keep_going = true;
            let mut segments = batch.segments.into_iter().peekable();
            while let Some((segment, start)) = segments.next() {
                let next_start = segments.peek().map(|(_, next)| *next);
                let from = usize::try_from(segment.census.record_start)
                    .map_err(|_| ChunkingError::Dimension)?;
                let to = from.checked_add(count).ok_or(ChunkingError::Dimension)?;
                let entry_row = slab.checkpoints[segment.entry as usize].row;
                let added = slab
                    .record_counts
                    .get(from..to)
                    .ok_or(ChunkingError::Dimension)?;
                let try_started = Instant::now();
                let allow_fast = !last_has_refusal || next_start.is_some();
                if allow_fast && self.cutter.try_segment(&segment.census, added) {
                    plan.add_fragment(&segment, entry_row, Some(&slab), added)?;
                    timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
                    continue;
                }
                timings.try_seg_ms += try_started.elapsed().as_secs_f64() * 1e3;
                let cut_span = info_span!("trace.cut", chunk = self.cutter.index).entered();
                let boundary_started = Instant::now();
                let mut cuts = Vec::new();
                let mut cycle = usize::try_from(entry_row).map_err(|_| ChunkingError::Dimension)?;
                let mut chunk_start = plan.start.row;
                plan.boundary_replays += 1;
                timings.boundary_replays += 1;
                let replayed = versions
                    .replay_detached_segment(
                        &plan.expander,
                        &slab,
                        &segment,
                        start,
                        slab_port_origin,
                        slab_post_origin,
                        |row, replay| {
                            let (fact, straddle) =
                                lower(self.bytecode, cycle, &row.row, row.second_word)?;
                            cycle += 1;
                            let event = row.port.map(PortEvent::Call).or(straddle);
                            if let Some(mut cut) = self.cutter.push_source(fact, event.as_ref())? {
                                let end = u64::try_from(cut.admitted_rows())
                                    .ok()
                                    .and_then(|rows| chunk_start.checked_add(rows))
                                    .ok_or(ChunkingError::Dimension)?;
                                chunk_start = end;
                                let end = replay.cut_at(end)?;
                                let successor = mem::replace(&mut cut.successor, Ok(()));
                                cuts.push((cut, end));
                                successor?;
                            }
                            Ok::<_, ChunkingError>(())
                        },
                    )
                    .map_err(ChunkingError::from)?;
                timings.boundary_ms += boundary_started.elapsed().as_secs_f64() * 1e3;
                if cuts.is_empty() {
                    drop(cut_span);
                    replayed?;
                    plan.add_fragment(&segment, entry_row, Some(&slab), added)?;
                    continue;
                }
                drop(cut_span);
                drop(chunk_span.take());
                let mut remaining_records = added.to_vec();
                let entry_cp = slab.checkpoints[segment.entry as usize];
                let exit_cp = slab.checkpoints[segment.exit as usize];
                let mut left_cursor = ReplayCursor {
                    checkpoint: entry_cp,
                    output_len: start.output_len,
                    panicked: start.panicked,
                    port_cursor: slab_port_origin + segment.port_start,
                    post_cursor: slab_post_origin
                        + slab
                            .ports
                            .get(segment.port_start as usize)
                            .map_or(slab.post_words.len() as u64, |port| port.post_start),
                };
                let mut port_start = segment.port_start;
                for (cut, end) in cuts {
                    let port_end = end.port_cursor();
                    if end.checkpoint().row > left_cursor.checkpoint.row {
                        let seg_added: Vec<_> = cut
                            .record_counts
                            .iter()
                            .zip(&plan.counts)
                            .map(|(total, prefix)| {
                                total.checked_sub(*prefix).ok_or(ChunkingError::Dimension)
                            })
                            .collect::<Result<_, _>>()?;
                        for (remaining, delta) in remaining_records.iter_mut().zip(&seg_added) {
                            *remaining = remaining
                                .checked_sub(*delta)
                                .ok_or(ChunkingError::Dimension)?;
                        }
                        plan.add_split_fragment(
                            Arc::clone(&slab),
                            Box::new([left_cursor, end.cursor()]),
                            port_start..port_end,
                            &seg_added,
                        )?;
                    }
                    left_cursor = end.cursor();
                    port_start = port_end;
                    let pub_cut_started = Instant::now();
                    let end = info_span!("trace.cut.publish", chunk = cut.index)
                        .in_scope(|| versions.publish(&end, &slab.tape))
                        .map_err(ChunkingError::from)?;
                    let ram = ChunkRam::Boundary(Image::new(end.ram)?);
                    timings.publish_ms += pub_cut_started.elapsed().as_secs_f64() * 1e3;
                    let stream_finish_started = Instant::now();
                    let (chunk_data, preexpanded) = finish_chunk0_stream(
                        chunk0_expander,
                        plan,
                        &cut,
                        &end.checkpoint,
                        SegmentData::default(),
                    )?;
                    timings.stream_ms += stream_finish_started.elapsed().as_secs_f64() * 1e3;
                    let chunk_timings = mem::take(timings);
                    if !consume(plan.cut_with_preexpanded(
                        cut,
                        &end.checkpoint,
                        ram,
                        chunk_data,
                        preexpanded,
                        chunk_timings,
                    )?)? {
                        keep_going = false;
                        break;
                    }
                }
                if !keep_going {
                    break;
                }
                replayed?;
                *chunk_span = Some(
                    info_span!("continuation.scout_chunk", chunk = self.cutter.index).entered(),
                );
                if left_cursor.checkpoint.row < exit_cp.row {
                    let (output_len, panicked) = match next_start {
                        Some(next) => (next.output_len, next.panicked),
                        None => (batch_end_cursor.output_len, batch_end_cursor.panicked),
                    };
                    let exit_cursor = ReplayCursor {
                        checkpoint: exit_cp,
                        output_len,
                        panicked,
                        port_cursor: slab_port_origin + segment.port_end,
                        post_cursor: slab_post_origin
                            + slab
                                .ports
                                .get(segment.port_end as usize)
                                .map_or(slab.post_words.len() as u64, |port| port.post_start),
                    };
                    plan.add_split_fragment(
                        Arc::clone(&slab),
                        Box::new([left_cursor, exit_cursor]),
                        port_start..segment.port_end,
                        &remaining_records,
                    )?;
                }
            }
            keep_going
        };
        scout.clear_undo();
        Ok(keep_going)
    }
}

const DEFAULT_SCOUT_PROBE_THREADS: usize = 2;
const MAX_PENDING_SEGMENTS: usize = 4096;
const POLL_PENDING_MASK: usize = 255;

fn max_worker_threads() -> usize {
    available_parallelism().map_or(1, NonZeroUsize::get)
}

#[cfg(test)]
struct ProbeTestHook {
    threads: usize,
    panic_jobs: Arc<AtomicUsize>,
}

enum ProbeOutcome {
    Admitted,
    Rejected,
    WorkerPanicked,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrainStatus {
    Admitted,
    Rejected,
    WorkerFailed,
}

struct ProbeJobGuard<'a> {
    shared: &'a ProbeShared,
    tx: &'a Sender<ProbeOutcome>,
    completed: bool,
}

impl ProbeJobGuard<'_> {
    fn finish(mut self, ok: bool) -> bool {
        self.completed = true;
        let outcome = if ok {
            ProbeOutcome::Admitted
        } else {
            ProbeOutcome::Rejected
        };
        self.tx.send(outcome).is_ok()
    }
}

impl Drop for ProbeJobGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut guard = self
                    .shared
                    .queue
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.0.clear();
                guard.1 = true;
            }
            self.shared.notify.notify_all();
            let _ = self.tx.send(ProbeOutcome::WorkerPanicked);
        }
    }
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.as_str()
    } else {
        "unknown panic payload"
    }
}

fn shutdown_failed_pool(
    probe_pool: &mut Option<ScoutProbePool>,
    probe_error: &mut Option<ChunkingError>,
) {
    if let Some(pool) = probe_pool.take() {
        if let Err(error) = pool.shutdown() {
            let _ = probe_error.get_or_insert(error);
        }
    }
}

struct PendingBatch {
    cutter: CutterBatchSnapshot,
    counts: Vec<u64>,
    fragments_len: usize,
    offsets_len: usize,
    segments: Vec<(Segment, SegmentStart)>,
}

impl PendingBatch {
    fn capture<S: BitsCommitmentProver>(cutter: &ChunkCutter<'_, S>, plan: &ExecutionPlan) -> Self {
        Self {
            cutter: cutter.save_batch_snapshot(),
            counts: plan.counts.clone(),
            fragments_len: plan.fragments.len(),
            offsets_len: plan.fragment_record_offsets.len(),
            segments: Vec::new(),
        }
    }
}

enum ProbeWork {
    Probes {
        joint: Box<JointBudget>,
        probes: Vec<(ChunkCensus, u8)>,
    },
    Replay(Box<SegmentReplayJob>),
}

struct SegmentReplayJob {
    entry: Checkpoint,
    exit: Checkpoint,
    tape: Vec<u64>,
    ports: Vec<PortRecord>,
    post_words: Vec<u64>,
    entry_row: u64,
    state: Box<(RecordBudget, JointBudget)>,
}

struct ProbeShared {
    queue: Mutex<(VecDeque<ProbeWork>, bool)>,
    notify: Condvar,
}

struct ScoutProbePool {
    shared: Arc<ProbeShared>,
    results: Receiver<ProbeOutcome>,
    workers: Vec<JoinHandle<()>>,
    dispatched: u64,
    completed: u64,
    rejected: bool,
    worker_failed: bool,
    warm_teardown: bool,
}

impl ScoutProbePool {
    fn new<S: BitsCommitmentProver>(
        verifier: &VerifierPreprocessing<S>,
        expander: &FragmentExpander,
        bytecode: &StaticBytecode,
        io: &MemoryLayout,
        warm_teardown: bool,
        #[cfg(test)] hook: Option<&ProbeTestHook>,
    ) -> Option<Self> {
        let threads = env::var("BINARY_JOLT_SCOUT_PROBE_THREADS")
            .map_or_else(
                |_| DEFAULT_SCOUT_PROBE_THREADS.min(rayon::current_num_threads().max(1)),
                |value| value.parse::<usize>().unwrap_or(0),
            )
            .min(max_worker_threads());
        #[cfg(test)]
        let threads = hook.map_or(threads, |hook| hook.threads);
        if threads == 0 {
            return None;
        }
        let first = S::probe_verifier(verifier)?;
        let mut verifiers = Vec::with_capacity(threads);
        verifiers.push(first);
        for _ in 1..threads {
            verifiers.push(S::probe_verifier(verifier)?);
        }
        let shared = Arc::new(ProbeShared {
            queue: Mutex::new((VecDeque::new(), false)),
            notify: Condvar::new(),
        });
        let (result_tx, results) = channel();
        let io = Arc::new(io.clone());
        let mut workers = Vec::with_capacity(threads);
        for worker_verifier in verifiers {
            let shared = Arc::clone(&shared);
            let result_tx = result_tx.clone();
            let expander = expander.clone();
            let bytecode = bytecode.clone();
            let io = Arc::clone(&io);
            #[cfg(test)]
            let panic_jobs = hook.map(|hook| Arc::clone(&hook.panic_jobs));
            let Ok(handle) = Builder::new()
                .name("scout-probe".into())
                .spawn(move || loop {
                    let work = {
                        let mut guard = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
                        loop {
                            if let Some(work) = guard.0.pop_front() {
                                break work;
                            }
                            if guard.1 {
                                return;
                            }
                            guard = shared
                                .notify
                                .wait(guard)
                                .unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    let job_guard = ProbeJobGuard {
                        shared: &shared,
                        tx: &result_tx,
                        completed: false,
                    };
                    #[cfg(test)]
                    if let Some(remaining) = panic_jobs.as_ref() {
                        let inject = remaining
                            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
                            .is_ok();
                        assert!(!inject, "injected probe worker panic");
                    }
                    let ok = match work {
                        ProbeWork::Probes { joint, probes } => {
                            probes.into_iter().all(|(census, ram)| {
                                joint.admits_exact_for(&worker_verifier, &census, Some(ram))
                            })
                        }
                        ProbeWork::Replay(mut job) => {
                            verify_replay_job(&worker_verifier, &expander, &bytecode, &io, &mut job)
                        }
                    };
                    if !job_guard.finish(ok) {
                        return;
                    }
                })
            else {
                break;
            };
            workers.push(handle);
        }
        if workers.is_empty() {
            return None;
        }
        Some(Self {
            shared,
            results,
            workers,
            dispatched: 0,
            completed: 0,
            rejected: false,
            worker_failed: false,
            warm_teardown,
        })
    }

    fn submit_work(&mut self, work: ProbeWork) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.0.push_back(work);
        }
        self.shared.notify.notify_one();
        self.dispatched += 1;
    }

    fn submit_probes(&mut self, joint: Box<JointBudget>, probes: Vec<(ChunkCensus, u8)>) {
        self.submit_work(ProbeWork::Probes { joint, probes });
    }

    fn submit_replay(&mut self, job: Box<SegmentReplayJob>) {
        self.submit_work(ProbeWork::Replay(job));
    }

    fn poll_nonblocking(&mut self) {
        loop {
            match self.results.try_recv() {
                Ok(ProbeOutcome::Admitted) => {
                    self.completed += 1;
                }
                Ok(ProbeOutcome::Rejected) => {
                    self.completed += 1;
                    self.rejected = true;
                }
                Ok(ProbeOutcome::WorkerPanicked) | Err(TryRecvError::Disconnected) => {
                    self.completed = self.dispatched;
                    self.rejected = true;
                    self.worker_failed = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
    }

    const fn is_idle(&self) -> bool {
        self.completed == self.dispatched
    }

    fn drain_blocking(&mut self) -> DrainStatus {
        if self.worker_failed {
            self.completed = self.dispatched;
            self.rejected = false;
            return DrainStatus::WorkerFailed;
        }
        while self.completed < self.dispatched {
            match self.results.recv() {
                Ok(ProbeOutcome::Admitted) => {
                    self.completed += 1;
                }
                Ok(ProbeOutcome::Rejected) => {
                    self.completed += 1;
                    self.rejected = true;
                }
                Ok(ProbeOutcome::WorkerPanicked) | Err(_) => {
                    self.completed = self.dispatched;
                    self.worker_failed = true;
                    break;
                }
            }
        }
        let status = if self.worker_failed {
            DrainStatus::WorkerFailed
        } else if self.rejected {
            DrainStatus::Rejected
        } else {
            DrainStatus::Admitted
        };
        self.rejected = false;
        status
    }

    fn signal_stop(&self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.0.clear();
            guard.1 = true;
        }
        self.shared.notify.notify_all();
    }

    fn stop_and_join(&mut self) -> Option<Box<dyn Any + Send>> {
        if self.workers.is_empty() {
            return None;
        }
        self.signal_stop();
        let mut first_panic = None;
        for handle in self.workers.drain(..) {
            if let Err(payload) = handle.join() {
                let _ = first_panic.get_or_insert(payload);
            }
        }
        first_panic
    }

    fn shutdown(mut self) -> Result<(), ChunkingError> {
        if !self.warm_teardown {
            if let Some(payload) = self.stop_and_join() {
                let message = panic_payload_message(&*payload);
                return Err(BinaryJoltProverError::Scheme(
                    format!("scout probe worker panicked: {message}").into(),
                )
                .into());
            }
            return Ok(());
        }
        if self.workers.is_empty() {
            return Ok(());
        }
        let join_latch = crate::prover::latch_warm_teardown_join();
        self.signal_stop();
        let mut first_message: Option<String> = None;
        for handle in self.workers.drain(..) {
            if let Err(payload) = handle.join() {
                crate::prover::latch_warm_teardown(true);
                crate::prover::record_warm_teardown_fault(|| {
                    "scout probe worker panicked".to_owned()
                });
                let _ = first_message
                    .get_or_insert_with(|| panic_payload_message(&*payload).to_owned());
                crate::prover::dispose_panic_payload(payload);
            }
        }
        if let Some(message) = first_message {
            return Err(BinaryJoltProverError::Scheme(
                format!("scout probe worker panicked: {message}").into(),
            )
            .into());
        }
        if let Some(latch) = join_latch {
            latch.release();
        }
        Ok(())
    }
}

impl Drop for ScoutProbePool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        if !self.warm_teardown {
            let _ = self.stop_and_join();
            return;
        }
        let _lease = crate::prover::enter_warm_teardown_lease(thread::panicking());
        self.signal_stop();
        for handle in self.workers.drain(..) {
            if let Err(payload) = handle.join() {
                crate::prover::record_warm_teardown_fault(|| {
                    "scout probe worker panicked".to_owned()
                });
                crate::prover::dispose_panic_payload(payload);
            }
        }
    }
}

fn build_replay_job(
    segment: &Segment,
    data: &SegmentData,
    entry_row: u64,
    state: Box<(RecordBudget, JointBudget)>,
) -> Result<Box<SegmentReplayJob>, ChunkingError> {
    let fragment = Fragment::from_segment(segment, data).map_err(ChunkingError::from)?;
    let mut ports = fragment.ports.to_vec();
    let post_words = if let Some(first) = ports.first() {
        let base = first.post_start;
        let start = usize::try_from(base).map_err(|_| ChunkingError::Dimension)?;
        let mut max_end = base;
        for port in &mut ports {
            let port_end = port
                .post_start
                .checked_add(port.post_count)
                .ok_or(ChunkingError::Dimension)?;
            max_end = max_end.max(port_end);
            port.post_start = port
                .post_start
                .checked_sub(base)
                .ok_or(ChunkingError::Dimension)?;
        }
        let end = usize::try_from(max_end).map_err(|_| ChunkingError::Dimension)?;
        fragment
            .post_words
            .get(start..end)
            .ok_or(ChunkingError::Dimension)?
            .to_vec()
    } else {
        Vec::new()
    };
    Ok(Box::new(SegmentReplayJob {
        entry: fragment.entry,
        exit: fragment.exit,
        tape: fragment.tape.to_vec(),
        ports,
        post_words,
        entry_row,
        state,
    }))
}

fn verify_replay_job(
    verifier: &VerifierPreprocessing<WhirBits>,
    expander: &FragmentExpander,
    bytecode: &StaticBytecode,
    io: &MemoryLayout,
    job: &mut SegmentReplayJob,
) -> bool {
    let SegmentReplayJob {
        entry,
        exit,
        ref tape,
        ref ports,
        ref post_words,
        entry_row,
        ref mut state,
    } = *job;
    let Ok(mut cycle) = usize::try_from(entry_row) else {
        return false;
    };
    let fragment = Fragment {
        entry,
        exit,
        tape,
        ports,
        post_words,
    };
    let code = bytecode.bytecode();
    let (budget, joint) = &mut **state;
    let mut admitted = true;
    let result = expander.visit(fragment, None, |row, _| {
        if !admitted {
            return Ok::<_, ChunkingError>(());
        }
        let (fact, straddle) = lower(code, cycle, &row.row, row.second_word)?;
        cycle += 1;
        let event = row.port.map(PortEvent::Call).or(straddle);
        let ports = match event.as_ref() {
            Some(event) => PortRam::source(event, io)?,
            None => PortRam::default(),
        };
        if !budget.accept_checked_verifier(&fact, ports, Some(joint), verifier) {
            admitted = false;
        }
        Ok(())
    });
    result.is_ok() && admitted
}

fn split_last_segment(
    data: &mut SegmentData,
    mut segment: Segment,
) -> Result<(SegmentData, Segment), ChunkingError> {
    let entry = data.checkpoints[segment.entry as usize];
    let exit = data.checkpoints[segment.exit as usize];
    let tape_start = entry
        .tape_cursor
        .checked_sub(data.tape_origin)
        .and_then(|start| usize::try_from(start).ok())
        .filter(|&start| start <= data.tape.len())
        .ok_or(ChunkingError::Dimension)?;
    let mut ports = data.ports.split_off(segment.port_start as usize);
    let post_start = ports
        .first()
        .map_or(data.post_words.len(), |port| port.post_start as usize);
    for port in &mut ports {
        port.post_start -= post_start as u64;
    }
    let tail = SegmentData {
        checkpoints: vec![entry, exit],
        tape: data.tape.split_off(tape_start),
        tape_origin: entry.tape_cursor,
        ports,
        post_words: data.post_words.split_off(post_start),
        record_counts: data
            .record_counts
            .split_off(segment.census.record_start as usize),
    };
    segment.entry = 0;
    segment.exit = 1;
    segment.port_start = 0;
    segment.port_end = tail.ports.len() as u64;
    segment.census.record_start = 0;
    Ok((tail, segment))
}

struct ExecutionPlan {
    expander: FragmentExpander,
    expand_cache: Arc<ExpandTableCache>,
    start: Checkpoint,
    fragments: Vec<PlannedFragment>,
    fragment_record_offsets: Vec<u64>,
    boundary_replays: usize,
    counts: Vec<u64>,
    classes: RecordClasses,
    slab_recycle: Option<SyncSender<SegmentData>>,
}

impl ExecutionPlan {
    fn add_fragment(
        &mut self,
        fragment: &Segment,
        entry_row: u64,
        data: Option<&Arc<SegmentData>>,
        counts: &[u64],
    ) -> Result<(), ChunkingError> {
        let output_offset = entry_row
            .checked_sub(self.start.row)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(ChunkingError::Dimension)?;
        self.fragments.push(PlannedFragment {
            data: data.cloned(),
            split: None,
            entry: fragment.entry,
            exit: fragment.exit,
            ports: fragment.port_start..fragment.port_end,
            output_offset,
        });
        self.fragment_record_offsets.extend_from_slice(&self.counts);
        for (total, segment) in self.counts.iter_mut().zip(counts) {
            *total += segment;
        }
        Ok(())
    }

    fn add_split_fragment(
        &mut self,
        data: Arc<SegmentData>,
        split: Box<[ReplayCursor; 2]>,
        ports: Range<u64>,
        counts: &[u64],
    ) -> Result<(), ChunkingError> {
        let output_offset = split[0]
            .checkpoint
            .row
            .checked_sub(self.start.row)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(ChunkingError::Dimension)?;
        self.fragments.push(PlannedFragment {
            data: Some(data),
            split: Some(split),
            entry: 0,
            exit: 0,
            ports,
            output_offset,
        });
        self.fragment_record_offsets.extend_from_slice(&self.counts);
        for (total, segment) in self.counts.iter_mut().zip(counts) {
            *total += segment;
        }
        Ok(())
    }

    fn cut(
        &mut self,
        cut: CutChunk,
        end: &Checkpoint,
        ram: ChunkRam,
        data: SegmentData,
    ) -> Result<PlannedChunk, ChunkingError> {
        self.cut_with_preexpanded(cut, end, ram, data, None, ScoutTimings::default())
    }

    fn cut_with_preexpanded(
        &mut self,
        cut: CutChunk,
        end: &Checkpoint,
        ram: ChunkRam,
        data: SegmentData,
        preexpanded: Option<PendingPreExpandedChunk>,
        timings: ScoutTimings,
    ) -> Result<PlannedChunk, ChunkingError> {
        let log_K_ram = cut.log_K_ram().ok_or(ChunkingError::Dimension)?;
        self.counts.fill(0);
        Ok(PlannedChunk {
            cut,
            start: mem::replace(&mut self.start, *end),
            end: *end,
            ram: Some(ram),
            data,
            slab_recycle: self.slab_recycle.clone(),
            classes: self.classes,
            expander: self.expander.clone(),
            expand_cache: Arc::clone(&self.expand_cache),
            fragments: mem::take(&mut self.fragments),
            fragment_record_offsets: mem::take(&mut self.fragment_record_offsets),
            log_K_ram,
            boundary_replays: mem::take(&mut self.boundary_replays),
            preexpanded,
            timings,
        })
    }
}

fn finish_chunk0_stream(
    expander: &mut Option<Chunk0StreamExpander>,
    plan: &mut ExecutionPlan,
    cut: &CutChunk,
    end: &Checkpoint,
    data: SegmentData,
) -> Result<(SegmentData, Option<PendingPreExpandedChunk>), ChunkingError> {
    if cut.index != 0 {
        return Ok((data, None));
    }
    let Some(active) = expander.take() else {
        return Ok((data, None));
    };
    if !active.is_active() {
        return Ok((data, None));
    }
    let final_ram = cut.log_K_ram().ok_or(ChunkingError::Dimension)?;
    let totals = plan.classes.offsets(&cut.record_counts)?;
    let fragments = mem::take(&mut plan.fragments);
    let offsets = mem::take(&mut plan.fragment_record_offsets);
    let preexpanded = active.submit_finish(
        fragments,
        offsets,
        Box::new(data),
        cut.admitted_rows(),
        cut.ending,
        end.pc,
        end.word_zero,
        &totals,
        final_ram,
        cut.census.map(Box::new),
    )?;
    Ok((SegmentData::default(), preexpanded))
}

impl<'a, S: BitsCommitmentProver> ChunkAssembler<'a, S> {
    pub fn assemble_planned(
        &mut self,
        plan: PlannedChunk,
        ram_released: impl FnOnce(),
    ) -> Result<AssembledChunk, ChunkingError> {
        self.assemble_planned_with(plan, ram_released, build_expansion_pool)
    }

    pub(in crate::continuation) fn assemble_planned_with(
        &mut self,
        plan: PlannedChunk,
        ram_released: impl FnOnce(),
        build_pool: impl FnOnce(usize) -> Result<ThreadPool, ChunkingError>,
    ) -> Result<AssembledChunk, ChunkingError> {
        self.assemble_planned_guarded(plan, ram_released, build_pool, true)
    }

    #[cfg(test)]
    pub(in crate::continuation) fn assemble_planned_without_deferred_spawn(
        &mut self,
        plan: PlannedChunk,
        ram_released: impl FnOnce(),
    ) -> Result<AssembledChunk, ChunkingError> {
        self.assemble_planned_guarded(plan, ram_released, build_expansion_pool, false)
    }

    fn assemble_planned_guarded(
        &mut self,
        plan: PlannedChunk,
        ram_released: impl FnOnce(),
        build_pool: impl FnOnce(usize) -> Result<ThreadPool, ChunkingError>,
        allow_deferred_spawn: bool,
    ) -> Result<AssembledChunk, ChunkingError> {
        if self.failed {
            return Err(ChunkingError::Dimension);
        }
        self.failed = true;
        let built =
            self.assemble_planned_inner(plan, ram_released, build_pool, allow_deferred_spawn)?;
        self.failed = false;
        Ok(built)
    }

    fn assemble_planned_inner(
        &mut self,
        mut plan: PlannedChunk,
        ram_released: impl FnOnce(),
        build_pool: impl FnOnce(usize) -> Result<ThreadPool, ChunkingError>,
        allow_deferred_spawn: bool,
    ) -> Result<AssembledChunk, ChunkingError> {
        let index = plan.index();
        let _span = info_span!("continuation.chunk", chunk = index).entered();
        let (checked, families) = self.preflight_plan(&plan)?;
        let (
            spare,
            recycled_final_ram,
            recycled_sparse,
            port_starts,
            port_words,
            precompile_records,
        ) = if let Some(RecycledChunkBuffers {
            columns,
            final_ram,
            initial_ram,
            port_starts,
            port_words,
            precompile_records,
        }) = self.retirement.as_ref().and_then(|slot| slot.recycle())
        {
            (
                Some(columns),
                final_ram,
                initial_ram,
                port_starts,
                port_words,
                precompile_records,
            )
        } else {
            (None, None, None, Vec::new(), Vec::new(), None)
        };
        // Expand directly at the admitted family layout when admitting so admission skips recoding.
        let layout = if self.admit {
            families.layout().clone()
        } else {
            checked.layout().clone()
        };
        let spare = spare.map(|(words_buf, digits_buf, mut bits_buf)| {
            let native_rows = self.log_T.cycles() << layout.log_sheets();
            if bits_buf.len() != native_rows {
                if let Some(slice) = Arc::get_mut(&mut bits_buf) {
                    release_large_slabs(&mut [], &mut [slice]);
                }
                (words_buf, digits_buf, Arc::from([]))
            } else {
                (words_buf, digits_buf, bits_buf)
            }
        });
        // Resident sealing needs short Rayon jobs at both ends of the shared BitZ/Keccak
        // proof while the assembler is replaying the next chunk. Create the private pool
        // before taking incoming RAM or releasing the scout snapshot so pool build failure
        // leaves incoming RAM untouched.
        let words = BinaryJoltWitness::ram_words(&layout)?;
        let configuration = layout.configuration();
        let deferred_chunk0 = index == 0
            && self.snapshots.is_some()
            && matches!(plan.ram, Some(ChunkRam::Boundary(_)));
        let (mut deferred_pool, keep_expansion_pool) = if deferred_chunk0 {
            let _ = u32::try_from(self.index).map_err(|_| ChunkingError::Dimension)?;
            let env_workers = env::var("BINARY_JOLT_EXPANSION_POOL_THREADS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok());
            let pool = if self.expansion_pool.is_none() {
                let default_workers = (rayon::current_num_threads() / 4).clamp(1, 4);
                let workers = env_workers
                    .filter(|&w| w != 0)
                    .unwrap_or(default_workers)
                    .min(max_worker_threads());
                Some(build_pool(workers)?)
            } else {
                None
            };
            let keep = configuration.xbigint() && configuration.xkeccak() && env_workers != Some(0);
            (pool, keep)
        } else {
            if index != 0
                && self.snapshots.is_some()
                && configuration.xbigint()
                && configuration.xkeccak()
                && self.expansion_pool.is_none()
            {
                let workers = env::var("BINARY_JOLT_EXPANSION_POOL_THREADS")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or_else(|| (rayon::current_num_threads() / 4).clamp(1, 4))
                    .min(max_worker_threads());
                if workers != 0 {
                    self.expansion_pool = Some(build_pool(workers)?);
                }
            }
            (None, false)
        };
        let record_precompiles = true;

        let pc_out = plan.end.pc;
        let admitted_rows = plan.admitted_rows() as u64;
        let declared = plan.cut.sizing.as_mut().and_then(|s| s.declared.take());
        enum BoundaryMode {
            DeferredChunk0 {
                ram: Image,
                recycled_final_ram: Option<Vec<u64>>,
                recycled_sparse: Option<Vec<(u64, u64)>>,
            },
            Materialized {
                snapshot: Option<(SnapshotIdentity, SealSnapshot)>,
                sparse: Vec<(u64, u64)>,
            },
            Terminal,
        }
        let (final_ram, boundary) = match plan.ram.take().ok_or(ChunkingError::Dimension)? {
            ChunkRam::Boundary(ram) if index == 0 && self.snapshots.is_some() => {
                // `Image` is an immutable CoW snapshot, so the scout can resume immediately
                // while RAM materialization and snapshot commit overlap chunk-0 expansion.
                ram_released();
                (
                    None,
                    BoundaryMode::DeferredChunk0 {
                        ram,
                        recycled_final_ram,
                        recycled_sparse,
                    },
                )
            }
            ChunkRam::Boundary(ram) => {
                // `Image` is an immutable CoW snapshot, so the scout can resume immediately.
                ram_released();
                let (final_ram, sparse) = self.run_in_expansion_pool(move || {
                    let mut final_ram = take_zeroed_ram(recycled_final_ram, words);
                    let mut sparse = recycled_sparse.unwrap_or_default();
                    info_span!("continuation.snapshot.sparse_image").in_scope(|| {
                        ram.copy_into_zeroed_and_sparse_reusing(&mut final_ram, &mut sparse)
                    })?;
                    drop(ram);
                    Ok::<_, ChunkingError>((final_ram, sparse))
                })?;
                let end = sparse.last().map_or(0, |&(index, _)| index as usize + 1);
                let snapshot = self
                    .snapshots
                    .is_none()
                    .then(|| commit_dense(&final_ram, end))
                    .transpose()?;
                resources::record_sparse(&sparse);
                (
                    Some(Arc::new(final_ram)),
                    BoundaryMode::Materialized { snapshot, sparse },
                )
            }
            ChunkRam::Terminal(scout) => {
                drop(recycled_sparse);
                let final_ram = self.run_in_expansion_pool(move || {
                    let mut final_ram = take_zeroed_ram(recycled_final_ram, words);
                    scout.copy_final_ram_into_zeroed(&mut final_ram);
                    drop(scout);
                    final_ram
                });
                ram_released();
                (Some(Arc::new(final_ram)), BoundaryMode::Terminal)
            }
        };
        let initial_ram = mem::take(&mut self.initial_ram);
        let request = Expansion {
            spare,
            port_starts,
            port_words,
            precompile_records,
            record_precompiles,
            layout,
            bytecode: self.preprocessing.shared_bytecode().clone(),
            io: &self.statement.device.memory_layout,
            cycles: self.log_T.cycles(),
            initial_ram,
            initial_registers: self.registers.clone(),
            final_ram,
            final_ram_words: words,
            defer_relayout: self.should_admit_chunk(index),
        };
        let built = match boundary {
            BoundaryMode::DeferredChunk0 {
                ram,
                recycled_final_ram,
                recycled_sparse,
            } => {
                // Chunk 0 builds while the device is idle; overlap its RAM materialization
                // and outgoing snapshot commit (on the calling thread so per-thread CUDA
                // telemetry and tracing stay inside the caller's active proof scope) with
                // chunk-0 expansion and admission on one scoped thread.
                let snapshots = self.snapshots.ok_or(ChunkingError::Dimension)?;
                let cut = u32::try_from(self.index).map_err(|_| ChunkingError::Dimension)?;
                let dispatch = tracing::dispatcher::get_default(Clone::clone);
                enum RamCommitOutcome {
                    RamErr(ChunkingError),
                    Committed(Result<Box<dyn ResidentSnapshot>, ChunkingError>),
                    Skipped,
                }
                struct AdmittedChunk0 {
                    statement: Statement,
                    witness: BinaryJoltWitness,
                    admission: Option<WitnessAdmission>,
                    r_out: Vec<u64>,
                    sparse: Vec<(u64, u64)>,
                    defer_admit: bool,
                }
                enum MainOutcome {
                    ExpandErr(ChunkingError),
                    RamChannelClosed(Arc<Vec<(u64, u64)>>),
                    WorkerPanicked,
                    AdmitErr {
                        error: ChunkingError,
                        initial_ram: Arc<Vec<(u64, u64)>>,
                    },
                    Admitted(Box<AdmittedChunk0>),
                }
                let in_rayon = rayon::current_thread_index().is_some();
                let mut request = request;
                let initial_ram_slot = Mutex::new(Some(mem::take(&mut request.initial_ram)));
                let scoped = {
                    let admit_mode = if !self.should_admit_chunk(self.index) {
                        Chunk0Admit::Skip
                    } else if let Some(preprocessing) = S::whir_preprocessing(self.preprocessing) {
                        match &self.advice {
                            Some(advice) if self.index == 0 => match advice.replay.as_ref() {
                                Some(replay) => Chunk0Admit::Genesis {
                                    preprocessing,
                                    replay,
                                    context: advice.execution.context(),
                                },
                                None if advice.resident_genesis => Chunk0Admit::ResidentGenesis {
                                    preprocessing,
                                    context: advice.execution.context(),
                                },
                                None => Chunk0Admit::InvalidAdvice,
                            },
                            Some(_) => Chunk0Admit::DeferToCaller,
                            None => Chunk0Admit::Assembled { preprocessing },
                        }
                    } else {
                        Chunk0Admit::DeferToCaller
                    };
                    let ram_pool = self
                        .expansion_pool
                        .as_ref()
                        .or(deferred_pool.as_ref())
                        .ok_or(ChunkingError::Dimension)?;
                    let base_statement = self.statement;
                    let entry_pc = self.entry_pc;
                    let snapshot_in = self.snapshot_in;
                    let initial_registers = self.registers.as_slice();
                    let chunk_index = self.index;
                    let worker_dispatch = dispatch.clone();
                    let initial_ram_ref = &initial_ram_slot;
                    thread::scope(|scope| {
                        let (ram_tx, ram_rx) = sync_channel::<(Arc<Vec<u64>>, Vec<(u64, u64)>)>(1);
                        let spawned = if allow_deferred_spawn {
                            Builder::new()
                                .name("chunk0-expand".into())
                                .stack_size(16 << 20)
                                .spawn_scoped(scope, move || {
                                    if let Some(initial_ram) = initial_ram_ref
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner)
                                        .take()
                                    {
                                        request.initial_ram = initial_ram;
                                    }
                                    let run_worker = move || match plan.expand(request, None) {
                                        Err(error) => {
                                            drop(ram_rx);
                                            MainOutcome::ExpandErr(error)
                                        }
                                        Ok(expanded) => {
                                            let Ok((final_ram, sparse)) = ram_rx.recv() else {
                                                return MainOutcome::RamChannelClosed(
                                                    expanded.witness.initial_ram,
                                                );
                                            };
                                            let actual_end = sparse
                                                .last()
                                                .map_or(0, |&(index, _)| index as usize + 1);
                                            let initial_ram_backup =
                                                Arc::clone(&expanded.witness.initial_ram);
                                            let placeholder =
                                                match placeholder_snapshot_identity(actual_end) {
                                                    Ok(placeholder) => placeholder,
                                                    Err(error) => {
                                                        return MainOutcome::AdmitErr {
                                                            error,
                                                            initial_ram: initial_ram_backup,
                                                        };
                                                    }
                                                };
                                            let mut witness = expanded.witness;
                                            witness.final_ram = final_ram;
                                            if let Some(profile) = declared {
                                                witness = witness.with_capacity_policy(
                                                    CapacityPolicy::Profile(profile),
                                                );
                                            }
                                            let r_out = witness.final_registers().to_vec();
                                            let mut statement = base_statement.clone();
                                            statement.continuation = Some(match snapshot_in {
                                                None => Continuation::First {
                                                    pc_in: entry_pc,
                                                    t_c: admitted_rows,
                                                    pc_out,
                                                    r_out: r_out.clone(),
                                                    snapshot_out: placeholder,
                                                },
                                                Some(snapshot_in) => Continuation::Middle {
                                                    pc_in: entry_pc,
                                                    c: chunk_index as u32,
                                                    t_c: admitted_rows,
                                                    pc_out,
                                                    r_in: initial_registers.to_vec(),
                                                    r_out: r_out.clone(),
                                                    snapshot_in,
                                                    snapshot_out: placeholder,
                                                },
                                            });
                                            match admit_chunk0(admit_mode, &statement, witness) {
                                                Ok((witness, admission, defer_admit)) => {
                                                    MainOutcome::Admitted(Box::new(
                                                        AdmittedChunk0 {
                                                            statement,
                                                            witness,
                                                            admission,
                                                            r_out,
                                                            sparse,
                                                            defer_admit,
                                                        },
                                                    ))
                                                }
                                                Err(error) => MainOutcome::AdmitErr {
                                                    error,
                                                    initial_ram: initial_ram_backup,
                                                },
                                            }
                                        }
                                    };
                                    tracing::dispatcher::with_default(&worker_dispatch, || {
                                        if in_rayon {
                                            ram_pool.install(run_worker)
                                        } else {
                                            run_worker()
                                        }
                                    })
                                })
                        } else {
                            Err(IoError::other(
                                "injected deferred chunk-0 thread spawn failure",
                            ))
                        };
                        let handle = match spawned {
                            Ok(handle) => handle,
                            Err(error) => return Err(error),
                        };
                        let commit_outcome = catch_unwind(AssertUnwindSafe(move || {
                            let copy_ram = move || {
                                let mut final_ram = take_zeroed_ram(recycled_final_ram, words);
                                let mut sparse = recycled_sparse.unwrap_or_default();
                                info_span!("continuation.snapshot.sparse_image").in_scope(
                                    || {
                                        ram.copy_into_zeroed_and_sparse_reusing(
                                            &mut final_ram,
                                            &mut sparse,
                                        )
                                    },
                                )?;
                                drop(ram);
                                Ok::<_, ChunkingError>((final_ram, sparse))
                            };
                            let copied = if in_rayon {
                                copy_ram()
                            } else {
                                ram_pool.install(move || {
                                    tracing::dispatcher::with_default(&dispatch, copy_ram)
                                })
                            };
                            match copied {
                                Err(error) => {
                                    drop(ram_tx);
                                    RamCommitOutcome::RamErr(error)
                                }
                                Ok((final_ram, sparse)) => {
                                    let actual_end =
                                        sparse.last().map_or(0, |&(index, _)| index as usize + 1);
                                    resources::record_sparse(&sparse);
                                    let final_ram = Arc::new(final_ram);
                                    let sent =
                                        ram_tx.send((Arc::clone(&final_ram), sparse)).is_ok();
                                    drop(ram_tx);
                                    if !sent {
                                        RamCommitOutcome::Skipped
                                    } else {
                                        let committed = info_span!("continuation.snapshot.total")
                                            .in_scope(|| {
                                                snapshots.commit_for_cut(
                                                    cut,
                                                    final_ram.as_slice(),
                                                    actual_end,
                                                )
                                            });
                                        RamCommitOutcome::Committed(committed)
                                    }
                                }
                            }
                        }));
                        let join_latch = crate::prover::latch_warm_teardown_join();
                        let main_outcome = match handle.join() {
                            Ok(outcome) => {
                                if let Some(latch) = join_latch {
                                    latch.release();
                                }
                                outcome
                            }
                            Err(payload) => {
                                crate::prover::latch_warm_teardown(true);
                                crate::prover::record_warm_teardown_fault(|| {
                                    "chunk-0 expansion worker panicked".to_owned()
                                });
                                crate::prover::dispose_panic_payload(payload);
                                MainOutcome::WorkerPanicked
                            }
                        };
                        Ok((main_outcome, commit_outcome))
                    })
                };
                let (main_outcome, commit_outcome) = match scoped {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        if let Some(initial_ram) = initial_ram_slot
                            .into_inner()
                            .unwrap_or_else(PoisonError::into_inner)
                        {
                            self.initial_ram = initial_ram;
                        }
                        return Err(BinaryJoltProverError::Scheme(Box::new(error)).into());
                    }
                };
                let restore_initial_ram = |assembler: &mut Self, outcome: MainOutcome| {
                    let backup = match outcome {
                        MainOutcome::Admitted(built) => {
                            let AdmittedChunk0 {
                                witness, admission, ..
                            } = *built;
                            drop(admission);
                            Some(witness.initial_ram)
                        }
                        MainOutcome::AdmitErr { initial_ram, .. }
                        | MainOutcome::RamChannelClosed(initial_ram) => Some(initial_ram),
                        MainOutcome::ExpandErr(_) | MainOutcome::WorkerPanicked => None,
                    };
                    if let Some(backup) = backup {
                        if let Ok(restored) = Arc::try_unwrap(backup) {
                            assembler.initial_ram = restored;
                        }
                    }
                };
                let commit_outcome = match commit_outcome {
                    Ok(outcome) => outcome,
                    Err(payload) => {
                        crate::prover::latch_warm_teardown(true);
                        crate::prover::record_warm_teardown_fault(|| {
                            "snapshot commit worker panicked".to_owned()
                        });
                        crate::prover::dispose_panic_payload(payload);
                        restore_initial_ram(self, main_outcome);
                        return Err(snapshot_worker_panic());
                    }
                };
                match main_outcome {
                    MainOutcome::WorkerPanicked => {
                        if let RamCommitOutcome::Committed(Ok(resident)) = commit_outcome {
                            resident.cancel();
                        }
                        return Err(chunk0_worker_panic());
                    }
                    MainOutcome::ExpandErr(error) => {
                        return Err(match commit_outcome {
                            RamCommitOutcome::RamErr(ram_err) => ram_err,
                            RamCommitOutcome::Committed(Ok(resident)) => {
                                resident.cancel();
                                error
                            }
                            RamCommitOutcome::Committed(Err(_)) | RamCommitOutcome::Skipped => {
                                error
                            }
                        });
                    }
                    MainOutcome::RamChannelClosed(initial_ram) => {
                        if let Ok(restored) = Arc::try_unwrap(initial_ram) {
                            self.initial_ram = restored;
                        }
                        return Err(match commit_outcome {
                            RamCommitOutcome::RamErr(error)
                            | RamCommitOutcome::Committed(Err(error)) => error,
                            RamCommitOutcome::Committed(Ok(resident)) => {
                                resident.cancel();
                                ChunkingError::Dimension
                            }
                            RamCommitOutcome::Skipped => ChunkingError::Dimension,
                        });
                    }
                    other => {
                        let resident = match commit_outcome {
                            RamCommitOutcome::Committed(Ok(resident)) => resident,
                            RamCommitOutcome::Committed(Err(error))
                            | RamCommitOutcome::RamErr(error) => {
                                restore_initial_ram(self, other);
                                return Err(error);
                            }
                            RamCommitOutcome::Skipped => {
                                restore_initial_ram(self, other);
                                return Err(ChunkingError::Dimension);
                            }
                        };
                        match other {
                            MainOutcome::Admitted(built) => {
                                let AdmittedChunk0 {
                                    mut statement,
                                    witness,
                                    admission,
                                    r_out,
                                    sparse,
                                    defer_admit,
                                } = *built;
                                let (witness, mut admission) = if defer_admit {
                                    let initial_ram_backup = Arc::clone(&witness.initial_ram);
                                    match self.admit_chunk(self.index, &statement, witness, true) {
                                        Ok(admitted) => admitted,
                                        Err(error) => {
                                            resident.cancel();
                                            if let Ok(restored) =
                                                Arc::try_unwrap(initial_ram_backup)
                                            {
                                                self.initial_ram = restored;
                                            }
                                            return Err(error);
                                        }
                                    }
                                } else {
                                    (witness, admission)
                                };
                                let identity = resident.identity();
                                set_statement_snapshot_out(&mut statement, identity);
                                if let Some(admission) = admission.as_mut() {
                                    admission.set_snapshot_out(identity);
                                }
                                self.initial_ram = sparse;
                                self.snapshot_in = Some(identity);
                                self.registers = r_out;
                                self.entry_pc = pc_out;
                                self.index += 1;
                                if keep_expansion_pool && self.expansion_pool.is_none() {
                                    self.expansion_pool = deferred_pool.take();
                                }
                                resources::record_witness(Some(&witness));
                                if let Some(advice) = &mut self.advice {
                                    drop(advice.replay.take());
                                    drop(advice.source.take());
                                }
                                BuiltChunk {
                                    statement,
                                    witness,
                                    snapshot_out: Some(SealSnapshot::Resident(resident)),
                                    admission,
                                }
                            }
                            MainOutcome::AdmitErr { error, initial_ram } => {
                                resident.cancel();
                                if let Ok(restored) = Arc::try_unwrap(initial_ram) {
                                    self.initial_ram = restored;
                                }
                                return Err(error);
                            }
                            MainOutcome::ExpandErr(_)
                            | MainOutcome::RamChannelClosed(_)
                            | MainOutcome::WorkerPanicked => {
                                resident.cancel();
                                return Err(ChunkingError::Dimension);
                            }
                        }
                    }
                }
            }
            BoundaryMode::Materialized { snapshot, sparse } => {
                let expanded = plan.expand(request, self.expansion_pool.as_ref())?;
                if let Some(snapshots) = self.snapshots.filter(|_| index > 0) {
                    snapshots.on_trace_expanded(index, &expanded.witness);
                }
                let (identity, snapshot) = match snapshot {
                    Some(snapshot) => snapshot,
                    None => info_span!("continuation.snapshot.total")
                        .in_scope(|| self.commit_snapshot(&expanded.witness, &sparse))?,
                };
                self.initial_ram = sparse;
                let r_in = mem::take(&mut self.registers);
                self.finish_built(
                    expanded.witness,
                    declared,
                    r_in,
                    pc_out,
                    Some((admitted_rows, pc_out, identity, snapshot)),
                    true,
                )?
            }
            BoundaryMode::Terminal => {
                let expanded = plan.expand(request, self.expansion_pool.as_ref())?;
                if let Some(snapshots) = self.snapshots.filter(|_| index > 0) {
                    snapshots.on_trace_expanded(index, &expanded.witness);
                }
                let r_in = mem::take(&mut self.registers);
                self.finish_built(expanded.witness, declared, r_in, pc_out, None, true)?
            }
        };
        Ok(AssembledChunk(built))
    }

    /// Advances the chunk boundary without proving the plan. Any pending
    /// expansion must succeed before the assembler advances.
    pub fn skip_planned(&mut self, plan: PlannedChunk) -> Result<SkippedChunk, ChunkingError> {
        if self.failed {
            return Err(ChunkingError::Dimension);
        }
        self.failed = true;
        let skipped = self.skip_planned_inner(plan)?;
        self.failed = false;
        Ok(skipped)
    }

    fn skip_planned_inner(
        &mut self,
        mut plan: PlannedChunk,
    ) -> Result<SkippedChunk, ChunkingError> {
        let index = plan.index();
        if index != self.index || self.advice.is_some() {
            return Err(ChunkingError::Dimension);
        }
        let pc = plan.end.pc;
        let registers: Vec<_> = std::iter::once(0)
            .chain(plan.end.registers)
            .take(self.registers.len())
            .collect();
        let _ = self.preflight_plan(&plan)?;
        if let Some(pending) = plan.preexpanded.take() {
            let _ = pending.join()?;
        }
        let outgoing = if let Some(ChunkRam::Boundary(ram)) = &plan.ram {
            let mut sparse = Vec::new();
            let (identity, snapshot) = rayon::in_place_scope(|scope| {
                scope.spawn(|_| sparse = ram.sparse());
                commit_version(ram)
            })?;
            self.initial_ram = sparse;
            Some((plan.admitted_rows() as u64, pc, identity, snapshot))
        } else {
            None
        };
        let initial = mem::take(&mut self.registers);
        let (statement, snapshot) = self.build_boundary(initial, &registers, outgoing);
        self.registers = registers;
        self.snapshot_in = snapshot.as_ref().map(SealSnapshot::identity);
        self.entry_pc = pc;
        self.index += 1;
        Ok(SkippedChunk {
            statement,
            snapshot,
        })
    }

    fn preflight_plan(
        &self,
        plan: &PlannedChunk,
    ) -> Result<(CheckedInputs<'a, S>, FamilyDescriptor), ChunkingError> {
        let snapshot_out = plan.snapshot_out_log_words()?;
        if plan
            .cut
            .sizing
            .as_ref()
            .and_then(|s| s.snapshot_out)
            .is_some_and(|expected| Some(expected) != snapshot_out)
        {
            return Err(ChunkingError::Dimension);
        }
        self.preflight_with_families(EdgeQuery {
            index: plan.index(),
            terminal: plan.is_terminal(),
            rows: plan.admitted_rows(),
            held: plan.cut.held,
            pc_out: plan.end.pc,
            access: plan.cut.accessed_ram_words(),
            sizing: plan.cut.sizing.as_ref(),
            snapshot_out,
            census: plan.cut.census.as_ref(),
        })
        .map_err(|error| self.ram.refusal(plan.index(), error))
    }
}

fn build_expansion_pool(workers: usize) -> Result<ThreadPool, ChunkingError> {
    ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)).into())
}

enum Chunk0Admit<'a> {
    Skip,
    InvalidAdvice,
    Genesis {
        preprocessing: &'a ProverPreprocessing<WhirBits>,
        replay: &'a AdviceReplay,
        context: &'a CheckedAdvisedExecution,
    },
    ResidentGenesis {
        preprocessing: &'a ProverPreprocessing<WhirBits>,
        context: &'a CheckedAdvisedExecution,
    },
    Assembled {
        preprocessing: &'a ProverPreprocessing<WhirBits>,
    },
    DeferToCaller,
}

fn admit_chunk0(
    mode: Chunk0Admit<'_>,
    statement: &Statement,
    witness: BinaryJoltWitness,
) -> Result<(BinaryJoltWitness, Option<WitnessAdmission>, bool), ChunkingError> {
    match mode {
        Chunk0Admit::Skip => Ok((witness, None, false)),
        Chunk0Admit::InvalidAdvice => Err(ChunkingError::Dimension),
        Chunk0Admit::Genesis {
            preprocessing,
            replay,
            context,
        } => {
            let (witness, admission) = WitnessAdmission::admit_genesis(
                preprocessing,
                statement,
                witness,
                replay,
                context,
            )?;
            Ok((witness, Some(admission), false))
        }
        Chunk0Admit::ResidentGenesis {
            preprocessing,
            context,
        } => {
            let (witness, admission) = WitnessAdmission::admit_resident_genesis(
                preprocessing,
                statement,
                witness,
                context,
            )?;
            Ok((witness, Some(admission), false))
        }
        Chunk0Admit::Assembled { preprocessing } => {
            let (witness, admission) =
                WitnessAdmission::admit_assembled(preprocessing, statement, witness, None)?;
            Ok((witness, Some(admission), false))
        }
        Chunk0Admit::DeferToCaller => Ok((witness, None, true)),
    }
}

fn snapshot_worker_panic() -> ChunkingError {
    BinaryJoltProverError::Scheme(Box::new(IoError::other("snapshot commit worker panicked")))
        .into()
}

fn chunk0_worker_panic() -> ChunkingError {
    BinaryJoltProverError::Scheme(Box::new(IoError::other(
        "chunk-0 expansion worker panicked",
    )))
    .into()
}

fn take_zeroed_ram(recycled: Option<Vec<u64>>, words: usize) -> Vec<u64> {
    const ZERO_STRIPE_WORDS: usize = 1 << 18;
    if let Some(mut ram) = recycled.filter(|ram| ram.capacity() >= words) {
        ram.resize(words, 0);
        ram.par_chunks_mut(ZERO_STRIPE_WORDS)
            .for_each(|stripe| stripe.fill(0));
        ram
    } else {
        vec![0; words]
    }
}

fn commit_dense(
    final_ram: &[u64],
    end: usize,
) -> Result<(SnapshotIdentity, SealSnapshot), ChunkingError> {
    #[cfg(test)]
    {
        use binary_jolt_tracer::segment::VersionCounts;
        VersionCounts::snapshot();
    }
    let snapshot = info_span!("continuation.snapshot.total").in_scope(|| {
        Snapshot::commit_word_source(end, |word| final_ram.get(word..end).unwrap_or_default())
    })?;
    resources::record_snapshot("outgoing_snapshot", Some(&snapshot));
    Ok((snapshot.identity(), SealSnapshot::Host(Box::new(snapshot))))
}

fn commit_version(ram: &Image) -> Result<(SnapshotIdentity, SealSnapshot), ChunkingError> {
    #[cfg(test)]
    {
        use binary_jolt_tracer::segment::VersionCounts;
        VersionCounts::snapshot();
    }
    let end = ram.nonzero_extent();
    let snapshot = info_span!("continuation.snapshot.total")
        .in_scope(|| Snapshot::commit_word_source(end, |word| ram.words_from(word)))?;
    resources::record_snapshot("outgoing_snapshot", Some(&snapshot));
    Ok((snapshot.identity(), SealSnapshot::Host(Box::new(snapshot))))
}

fn lower(
    bytecode: &Bytecode,
    cycle: usize,
    source: &SourceTraceRow,
    second: Option<SecondWord>,
) -> Result<(CycleFacts, Option<PortEvent>), ChunkingError> {
    let index = bytecode
        .index_of_pc(source.pc())
        .ok_or(ChunkingError::Dimension)?;
    let row = &bytecode.rows()[index];
    let rd_pre_value = source
        .register_value(row.rd)
        .ok_or(ChunkingError::Dimension)?;
    let store = row.variant.is_some_and(Variant::is_store);
    let ram_address = source.ram_address();
    let ram_word_index = ram_address.saturating_sub(bytecode.lowest_address()) / WORD_BYTES;
    let ram_pre_value = source.ram_pre_value();
    let ram_post_value = source.ram_post_value();
    let fact = CycleFacts {
        bytecode_index: index as u32,
        rs1_value: source
            .register_value(row.rs1)
            .ok_or(ChunkingError::Dimension)?,
        rs2_value: source
            .register_value(row.rs2)
            .ok_or(ChunkingError::Dimension)?,
        rd_pre_value,
        rd_post_value: if store {
            rd_pre_value
        } else {
            source.rd_post_value()
        },
        ram_word_index,
        ram_pre_value,
        ram_post_value: if store && second.is_some() {
            ram_pre_value
        } else {
            ram_post_value
        },
        next_pc: source.next_pc(),
        ..CycleFacts::default()
    };
    let Some(second) = second else {
        return Ok((fact, None));
    };
    let kind = row
        .variant
        .and_then(|variant| variant.line_for(bytecode.configuration()).access)
        .and_then(|access| access.kind)
        .ok_or(ChunkingError::MissingStraddle { cycle })?;
    let offset = fact.rs2_value.wrapping_add(row.imm) % WORD_BYTES;
    let event = StraddleCycle {
        cycle,
        pair: Pair {
            kind,
            offset: offset as u8,
        },
        words: PortWords {
            first_address: ram_address,
            pre_words: vec![ram_pre_value, second.pre_value],
            xor_deltas: store.then(|| {
                vec![
                    ram_pre_value ^ ram_post_value,
                    second.pre_value ^ second.post_value,
                ]
            }),
        },
    };
    Ok((fact, Some(PortEvent::Straddle(event))))
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_tracer::{segment::Scout, BinaryJoltProgram};
    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        statement::{Statement, TraceExponent},
        whir::WhirBits,
    };
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_program::execution::TraceInputs;
    use jolt_riscv::JOLT_SUCCESS_WORD;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::{ChunkBuilder, ChunkingError, ProverPreprocessing};
    use crate::witness_fixtures::asm;

    // keep: (b) A probe worker panic with 1 or 2 workers must not hang and must surface an error.
    #[test]
    fn scout_probe_worker_panic_returns_without_hang() -> Result<(), Box<dyn Error>> {
        let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
        let policy =
            DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
        let admission = Admission::admit(policy, &row.encode())?;
        let words = [asm::addi(5, 0, 3), asm::addi(6, 5, 1), JOLT_SUCCESS_WORD];
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 32,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: Some(0x1000),
        };
        let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            true,
            row.fields().configuration,
            &admission,
        )?;
        let (decoded, memory, protected) = admitted.into_parts();
        let statement = Statement {
            continuation: None,
            device: JoltDevice::new(&memory),
        };
        let advice = [1_u8; 8];
        let source = BinaryJoltProgram::from_rv64_image_with_profile(
            elf,
            Vec::new(),
            decoded,
            prep.bytecode().configuration().source_profile(),
        );
        let inputs = TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory);
        let params = prep.registered_parameters()?;
        let trace = TraceExponent::literal::<6>();
        for threads in [1_usize, 2] {
            let cutter = ChunkBuilder::new(&prep, &statement, trace, None, &params)?
                .with_ram_exponent(10)?
                .with_scout_advice(&advice, 4)?
                .into_scout_cutter()?
                .with_probe_test_hook(threads, 1);
            let result = cutter.plan_execution(
                |domains, ram_image| {
                    Ok(Scout::for_program(
                        &source,
                        prep.bytecode(),
                        DecodeMode::DataHoles,
                        Some(protected.clone()),
                        inputs.clone(),
                        domains,
                        ram_image,
                    )?)
                },
                |_| Ok(()),
                |_| Ok::<_, ChunkingError>(true),
            );
            let Err(error) = result else {
                return Err(format!("expected probe panic error for {threads} worker(s)").into());
            };
            assert!(
                error.to_string().contains("scout probe worker panicked"),
                "threads={threads}: {error}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "stream finish saturation watchdog test"
)]
mod stream_finish_tests {
    use std::{
        sync::{
            mpsc::{channel, sync_channel},
            Arc, Barrier, Mutex,
        },
        thread,
        time::Duration,
    };

    use binary_jolt_arith::{Addon, Configuration, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_trace::preprocess_with_configuration;
    use binary_jolt_tracer::{segment::SegmentData, BinaryJoltProgram, SourceTracerBackend};
    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        program::{MachineConfig, ProgramMode},
        statement::Statement,
        whir::WhirBits,
    };
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_program::execution::TraceInputs;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::{
        Chunk0StreamConfig, Chunk0StreamExpander, ChunkBuilder, ChunkEnd, ChunkingError,
        STREAM_BATCH_SEGMENTS,
    };
    use crate::{prover::ProverPreprocessing, witness_fixtures::asm};

    // keep: (b) stream finish runs on the stream worker without blocking on a saturated global pool
    #[test]
    fn stream_finish_completes_under_saturated_global_pool_watchdog() {
        assert_eq!(STREAM_BATCH_SEGMENTS, 2048);

        let cfg = Configuration::RV64I.with(Addon::M);
        // RV64M `divu x5, x5, x5` ensures IntegerBuffers::merge processes a non-empty bucket.
        const DIVU_X5_X5_X5: u32 = 0x0252_d2b3;
        let mut words = Vec::with_capacity(36);
        words.push(asm::addi(5, 0, 7));
        words.push(DIVU_X5_X5_X5);
        words.resize(35, asm::addi(0, 0, 0));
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
        let log_t = TraceExponent::literal::<5>();
        let params = Default::default();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let cutter = ChunkBuilder::new(&prep, &stmt, log_t, None, &params)
            .unwrap()
            .into_scout_cutter()
            .unwrap();
        let stride = cutter.record_domains().unwrap().count();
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
        assert_eq!(plan.admitted_rows(), log_t.cycles());
        assert_ne!(
            plan.m_record_counts().unwrap().into_iter().sum::<usize>(),
            0
        );

        let admitted_rows = plan.admitted_rows();
        let log_k_ram = plan.log_K_ram;
        let end_pc = plan.end.pc;
        let end_word_zero = plan.end.word_zero;
        let totals = plan.classes.offsets(&plan.cut.record_counts).unwrap();
        let (recycle_tx, recycle_rx) = sync_channel::<SegmentData>(1);
        let mut expander = Chunk0StreamExpander::new(Box::new(Chunk0StreamConfig {
            bytecode: prep.shared_bytecode().clone(),
            io: stmt.device.memory_layout.clone(),
            cycles: log_t.cycles(),
            log_K_bytecode: prep.bytecode().log_K(),
            lowest_address: prep.bytecode().lowest_address(),
            configuration: prep.bytecode().configuration(),
            classes: plan.classes,
            stride,
            expander: plan.expander,
            expand_cache: plan.expand_cache,
            slab_recycle: Some(recycle_tx),
            verifier: None,
            genesis: Box::new(stmt.clone()),
            log_T: log_t,
            warm_teardown: false,
        }));
        expander
            .push_batch(
                plan.fragments,
                plan.fragment_record_offsets,
                Arc::new(plan.data),
                admitted_rows,
                &totals,
                log_k_ram,
                None,
            )
            .unwrap();
        let _ = recycle_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("chunk0 batch expansion timed out");

        let (done_tx, done_rx) = channel();
        let driver = thread::spawn(move || {
            let workers = rayon::current_num_threads();
            let entered = Barrier::new(workers);
            let finished = Barrier::new(workers);
            let expander = Mutex::new(Some(expander));
            let outcomes = rayon::broadcast(|ctx| {
                let _ = entered.wait();
                let ok = if ctx.index() == 0 {
                    let exp = expander.lock().unwrap().take().unwrap();
                    let pending = exp
                        .submit_finish(
                            Vec::new(),
                            Vec::new(),
                            Box::new(SegmentData::default()),
                            admitted_rows,
                            ChunkEnd::Cut,
                            end_pc,
                            end_word_zero,
                            &totals,
                            log_k_ram,
                            None,
                        )
                        .unwrap()
                        .unwrap();
                    let _pre = pending.join().unwrap();
                    true
                } else {
                    false
                };
                let _ = finished.wait();
                ok
            });
            let _ = done_tx.send(outcomes.into_iter().any(|ok| ok));
        });
        let completed = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("stream finish deadlocked a saturated global Rayon pool");
        assert!(completed);
        driver.join().unwrap();
    }
}
