use std::{
    collections::VecDeque,
    convert::Infallible,
    mem::MaybeUninit,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc, Mutex, PoisonError,
    },
    thread,
};

use super::{
    checkpoint::SourceCheckpoint,
    ram::RamWords,
    segment::{
        ram_version::{DirtyPages, PAGE_WORDS},
        RamVersion,
    },
    sink::{SourceChunk, SourceChunkSink, SourceSinkError},
    CallRecords, RowSink, SourceCpu, SourceExecution, SourceProgram,
};
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{PortCounts, PortCycle, SecondWord, SourceExecutionError, SourceTraceRow};
use jolt_program::execution::{ExecutionDimensions, TraceError};
use rayon::{Scope, Yield};

/// Chunks `OrderedChunks::record_ahead` lets the execution pass queue while
/// one is pushed.
const RECORDED_AHEAD: usize = 2;

struct ReplayCheckpoint {
    boundary: SourceCheckpoint,
    ram: RamVersion,
    touched: usize,
    ram_words: usize,
}

impl ReplayCheckpoint {
    fn initial(execution: &SourceExecution) -> Self {
        let (image, touched) = execution.cpu.ram.data.flat_parts();
        Self {
            boundary: SourceCheckpoint::capture(&execution.cpu),
            ram: RamVersion::from_flat(&image[..touched]),
            touched,
            ram_words: image.len(),
        }
    }

    fn advance(&self, execution: &SourceExecution, dirty: &[u64]) -> Self {
        let (image, touched) = execution.cpu.ram.data.flat_parts();
        Self {
            boundary: SourceCheckpoint::capture(&execution.cpu),
            ram: self.ram.refresh_flat(&image[..touched], dirty),
            touched,
            ram_words: image.len(),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "the version belongs to this execution's RAM backing"
    )]
    fn install(&self, worker: &mut SourceCpu) {
        self.boundary.install(worker);
        worker
            .ram
            .data
            .install_version(&self.ram, self.touched, self.ram_words)
            .expect("a replay version fits its source RAM backing");
    }
}

enum EndBoundary<'a> {
    Version(Arc<ReplayCheckpoint>),
    Final {
        boundary: Box<SourceCheckpoint>,
        memory: &'a RamWords,
    },
}

struct Completion {
    index: usize,
    worker: SourceCpu,
    /// The replayed rows of a chunk issued without a reserved window.
    rows: Option<Vec<SourceTraceRow>>,
    second_words: Vec<SecondWord>,
    calls: CallRecords,
}

/// A replayed chunk as storage accepts it: ordinal, rows when it had no
/// window, second words and memory call records.
type Replayed = (
    usize,
    Option<Vec<SourceTraceRow>>,
    Vec<SecondWord>,
    CallRecords,
);

impl Completion {
    fn reclaim(self, idle: &mut Vec<SourceCpu>) -> Replayed {
        idle.push(self.worker);
        (self.index, self.rows, self.second_words, self.calls)
    }
}

#[derive(Debug)]
struct ReplayFailed;

struct Completions(Receiver<Result<Completion, ReplayFailed>>);

impl Completions {
    /// Returns the next completion, running queued replays until one arrives. A replay must be
    /// outstanding: the execution pass holds a sender, so `recv` would otherwise block forever.
    #[cold]
    #[inline(never)]
    #[expect(clippy::expect_used)]
    fn wait(&self) -> Result<Completion, ReplayFailed> {
        loop {
            if let Some(completion) = self.0.try_iter().next() {
                return completion;
            }
            match rayon::yield_now() {
                Some(Yield::Executed) => {}
                // Replays spawned on a worker enter only that worker's deque, and replays neither
                // block nor nest rayon work, so after Idle each outstanding replay is running to
                // completion or has sent. Off the pool, replays wait in the injector for the
                // pool's workers.
                Some(Yield::Idle) | None => {
                    return self.0.recv().expect("source replay sender exists")
                }
            }
        }
    }
}

struct ReplayPanic<'a> {
    panicked: &'a AtomicBool,
    sender: &'a Sender<Result<Completion, ReplayFailed>>,
    #[cfg(test)]
    index: usize,
    #[cfg(test)]
    hook: &'a Option<ScheduleHook>,
}

/// Dropped only by unwinding: a replay forgets it after sending its completion, so a replay
/// run while the thread is already unwinding cannot report a failure it did not have.
impl Drop for ReplayPanic<'_> {
    fn drop(&mut self) {
        self.panicked.store(true, Ordering::Release);
        let _ = self.sender.send(Err(ReplayFailed));
        #[cfg(test)]
        observe(self.hook, ScheduleEvent::Sent(self.index));
    }
}

/// Scheduler progress observed by tests. `Replayed` and `Sent` are called on
/// the replay's thread. The execution-pass step task reports its claim, or
/// `StepUnclaimed`, and its `StepFinished` on the thread that runs it. The
/// rest are called on the calling thread.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScheduleEvent {
    /// The replay passed its boundary check; it sends its completion next.
    Replayed(usize),
    /// The replay's completion, or its failure, is in the channel.
    Sent(usize),
    Issued(usize),
    /// The execution pass received a replay's completion; storage accepts it next.
    Received(usize),
    /// The execution pass is about to wait for a completion.
    Waiting,
    /// The execution pass failed; the drain of issued chunks follows.
    ExecutionStopped,
    /// The next execution pass step was spawned as a task; delivery continues here.
    StepSpawned,
    /// The execution pass step was claimed by its task or by the calling thread.
    StepClaimed {
        by_task: bool,
    },
    /// The task found the step claimed or withdrawn and did not run it.
    StepUnclaimed,
    /// The claimed execution pass step returned.
    StepFinished,
    /// The calling thread is about to block until the task's step returns.
    AwaitingStep,
    /// A storage error or replay failure ended delivery during the execution pass
    /// step. The step was withdrawn first, which takes it only if no thread
    /// had claimed it.
    DeliveryStopped,
}

#[cfg(test)]
pub(super) type ScheduleHook = Arc<dyn Fn(ScheduleEvent) + Send + Sync>;

#[cfg(test)]
// Replay tasks store the optional hook by value.
#[expect(clippy::ref_option)]
fn observe(hook: &Option<ScheduleHook>, event: ScheduleEvent) {
    if let Some(hook) = hook {
        hook(event);
    }
}

struct Replay<'a> {
    index: usize,
    start: Arc<ReplayCheckpoint>,
    end: EndBoundary<'a>,
    count: usize,
    first_cycle: usize,
    window: Option<&'a mut [MaybeUninit<SourceTraceRow>]>,
    record_precompiles: bool,
    #[cfg(test)]
    hook: Option<ScheduleHook>,
}

impl<'a> Replay<'a> {
    #[expect(clippy::expect_used)]
    fn spawn(
        self,
        scope: &Scope<'a>,
        program: &'a SourceProgram,
        worker: Option<SourceCpu>,
        create_worker: impl FnOnce() -> SourceCpu + Send + 'a,
        sender: Sender<Result<Completion, ReplayFailed>>,
        panicked: &'a AtomicBool,
    ) {
        scope.spawn(move |_| {
            #[cfg(test)]
            let (index, hook) = (self.index, self.hook.clone());
            let guard = ReplayPanic {
                panicked,
                sender: &sender,
                #[cfg(test)]
                index,
                #[cfg(test)]
                hook: &hook,
            };
            let worker = worker.unwrap_or_else(create_worker);
            let completion = self.run(program, worker);
            sender
                .send(Ok(completion))
                .expect("source execution pass receiver exists");
            std::mem::forget(guard);
            #[cfg(test)]
            observe(&hook, ScheduleEvent::Sent(index));
        });
    }

    #[expect(clippy::panic, reason = "replay must match the first pass")]
    #[expect(clippy::single_match_else)]
    fn run(self, program: &SourceProgram, mut worker: SourceCpu) -> Completion {
        self.start.install(&mut worker);
        let mut dimensions = ExecutionDimensions {
            trace_length: self.first_cycle,
            ..Default::default()
        };
        let windowed = self.window.is_some();
        let mut rows = Vec::new();
        let mut second_words = Vec::new();
        let mut calls = CallRecords::new(self.record_precompiles);
        let sink = match self.window {
            Some(window) => {
                assert_eq!(window.len(), self.count);
                RowSink::Window(window)
            }
            None => {
                rows.reserve(self.count);
                RowSink::WithSecondWords {
                    rows: &mut rows,
                    second_words: &mut second_words,
                    calls: &mut calls,
                }
            }
        };
        let _ = program
            .run_steps(&mut worker, &mut dimensions, sink, Some(self.count))
            .unwrap_or_else(|error| {
                panic!("source chunk {}: replay failed: {error:?}", self.index)
            });
        match self.end {
            EndBoundary::Version(checkpoint) => checkpoint.boundary.check(
                &worker,
                self.index,
                checkpoint.ram.nonzero_words(),
                checkpoint.ram_words,
            ),
            EndBoundary::Final { boundary, memory } => {
                let (expected, touched) = memory.flat_parts();
                let nonzero = expected[..touched]
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, value)| value != 0)
                    .map(|(index, value)| (index as u64, value));
                boundary.check(&worker, self.index, nonzero, expected.len());
            }
        }
        #[cfg(test)]
        observe(&self.hook, ScheduleEvent::Replayed(self.index));
        Completion {
            index: self.index,
            worker,
            rows: (!windowed).then_some(rows),
            second_words,
            calls,
        }
    }
}

/// Output storage of the chunk scheduler, chosen before execution. Credit is
/// the number of issued chunks minus `delivered`; ordinal zero is issued and
/// stored by the execution pass.
pub(super) trait ChunkStorage<'w> {
    type Error;

    /// Whether accepting completions is worth overlapping with the next
    /// execution pass step rather than running before it.
    const OVERLAPS_CENSUS: bool;

    fn record_precompiles(&self) -> bool {
        false
    }

    /// Records ordinal zero in the execution pass and returns whether execution continues.
    fn trace_log_first(
        &mut self,
        execution: &mut SourceExecution,
        chunk_size: usize,
    ) -> Result<bool, SourceSinkError<Self::Error>>;

    /// Storage for the next issued chunk of `count` rows: a reserved window, or
    /// `None` for rows the replay owns.
    fn window(&mut self, count: usize) -> Option<&'w mut [MaybeUninit<SourceTraceRow>]>;

    /// Accepts a replayed chunk.
    fn complete(&mut self, replayed: Replayed) -> Result<(), SourceSinkError<Self::Error>>;

    fn delivered(&self) -> usize;
}

/// Direct contiguous windows in the reserved spare capacity of one vector.
/// Once a chunk does not fit, it and every later chunk overflow into owned
/// rows that are appended in ordinal order after the windows.
struct ContiguousRows<'w> {
    spare: &'w mut [MaybeUninit<SourceTraceRow>],
    written: usize,
    overflowed: bool,
    overflow: Vec<(usize, Vec<SourceTraceRow>)>,
    completed: usize,
}

impl<'w> ChunkStorage<'w> for ContiguousRows<'w> {
    type Error = Infallible;
    const OVERLAPS_CENSUS: bool = false;

    fn trace_log_first(
        &mut self,
        execution: &mut SourceExecution,
        chunk_size: usize,
    ) -> Result<bool, SourceSinkError<Infallible>> {
        let trace = |error| SourceSinkError::Trace(SourceExecutionError::Source(error));
        let first_count = chunk_size.min(self.spare.len());
        let (first, rest) = std::mem::take(&mut self.spare).split_at_mut(first_count);
        self.spare = rest;
        let rows_before = execution.dimensions.trace_length;
        let mut more = execution
            .program
            .run_steps(
                &mut execution.cpu,
                &mut execution.dimensions,
                RowSink::Window(first),
                Some(first_count),
            )
            .map_err(trace)?;
        self.written = execution.dimensions.trace_length - rows_before;
        let mut first_overflow = Vec::new();
        if more && self.written < chunk_size {
            more = execution
                .program
                .run_steps(
                    &mut execution.cpu,
                    &mut execution.dimensions,
                    RowSink::Vec(&mut first_overflow),
                    Some(chunk_size - self.written),
                )
                .map_err(trace)?;
        }
        self.overflowed = !first_overflow.is_empty();
        if self.overflowed {
            self.overflow.push((0, first_overflow));
        }
        self.completed = 1;
        Ok(more)
    }

    fn window(&mut self, count: usize) -> Option<&'w mut [MaybeUninit<SourceTraceRow>]> {
        self.overflowed |= count > self.spare.len();
        if self.overflowed {
            return None;
        }
        let (window, rest) = std::mem::take(&mut self.spare).split_at_mut(count);
        self.spare = rest;
        self.written += count;
        Some(window)
    }

    fn complete(
        &mut self,
        (ordinal, rows, ..): Replayed,
    ) -> Result<(), SourceSinkError<Infallible>> {
        self.overflow.extend(rows.map(|rows| (ordinal, rows)));
        self.completed += 1;
        Ok(())
    }

    fn delivered(&self) -> usize {
        self.completed
    }
}

/// Owned streaming chunks, pushed to the sink in ordinal order. A chunk's
/// credit returns only when its `push` returns.
pub(super) struct OrderedChunks<S> {
    pub(super) sink: S,
    /// Chunks from `next_ordinal` on; `None` marks one still replaying.
    pending: VecDeque<Option<RecordedChunk>>,
    next_ordinal: usize,
    counts: PortCounts,
    ports: bool,
    record_precompiles: bool,
}

struct RecordedChunk {
    source: SourceChunk,
    ports: Vec<PortCycle>,
    records: Option<ExecutionRecords>,
}

impl RecordedChunk {
    fn new(
        ordinal: usize,
        rows: Vec<SourceTraceRow>,
        second_words: Vec<SecondWord>,
        calls: CallRecords,
    ) -> Self {
        Self {
            source: SourceChunk {
                ordinal,
                first_cycle: 0,
                rows,
                second_words,
                gf_pairs: calls.gf_pairs,
            },
            ports: calls.ports,
            records: calls.execution,
        }
    }
}

impl<S: SourceChunkSink> OrderedChunks<S> {
    pub(super) fn new(sink: S, ports: bool) -> Self {
        let record_precompiles = sink.record_precompiles();
        Self {
            sink,
            pending: VecDeque::new(),
            next_ordinal: 0,
            counts: PortCounts::default(),
            ports,
            record_precompiles,
        }
    }

    /// Records the next chunk in the execution pass and pushes it. Returns whether
    /// execution continues.
    pub(super) fn record(
        &mut self,
        execution: &mut SourceExecution,
        chunk_size: usize,
    ) -> Result<bool, SourceSinkError<S::Error>> {
        let (chunk, more) = execution
            .record(chunk_size, self.record_precompiles)
            .map_err(SourceSinkError::Trace)?;
        self.deliver(chunk)?;
        Ok(more)
    }

    /// Records every chunk on a scoped thread, at most `RECORDED_AHEAD` chunks
    /// ahead of the one this thread pushes, so the execution pass runs while
    /// `push` does. Chunks and the first trace error arrive in execution
    /// order, so the result is the serial one.
    pub(super) fn record_ahead(
        &mut self,
        execution: &mut SourceExecution,
        chunk_size: usize,
    ) -> Result<(), SourceSinkError<S::Error>> {
        let (sender, receiver) = mpsc::sync_channel(RECORDED_AHEAD);
        let record_precompiles = self.record_precompiles;
        thread::scope(|scope| {
            let _recorder = scope.spawn(move || loop {
                let recorded = execution.record(chunk_size, record_precompiles);
                let more = matches!(recorded, Ok((_, true)));
                if sender.send(recorded).is_err() || !more {
                    break;
                }
            });
            // Returning early drops the receiver, so a recording thread
            // waiting to send stops.
            for recorded in receiver {
                let (chunk, _) = recorded.map_err(SourceSinkError::Trace)?;
                self.deliver(chunk)?;
            }
            Ok(())
        })
    }

    fn deliver(
        &mut self,
        RecordedChunk {
            source: mut chunk,
            ports,
            records,
        }: RecordedChunk,
    ) -> Result<(), SourceSinkError<S::Error>> {
        chunk.ordinal = self.next_ordinal;
        chunk.first_cycle = self.counts.rows;
        let len = chunk.rows.len();
        let mut next = self.counts;
        let ports = if self.ports {
            next = next
                .checked_extend(len, &ports)
                .ok_or(SourceSinkError::Trace(SourceExecutionError::Trace(
                    TraceError::Backend("source port trace counts overflow"),
                )))?;
            Some((ports, next))
        } else {
            next.rows += len;
            None
        };
        match (records, ports) {
            (Some(records), ports) => self.sink.push_with_records(chunk, ports, records),
            (None, Some((ports, counts))) => self.sink.push_with_ports(chunk, ports, counts),
            (None, None) => self.sink.push(chunk),
        }
        .map_err(SourceSinkError::Sink)?;
        self.counts = next;
        self.next_ordinal += 1;
        Ok(())
    }
}

impl<'w, S: SourceChunkSink> ChunkStorage<'w> for OrderedChunks<S> {
    type Error = S::Error;
    const OVERLAPS_CENSUS: bool = true;

    fn record_precompiles(&self) -> bool {
        self.record_precompiles
    }

    fn trace_log_first(
        &mut self,
        execution: &mut SourceExecution,
        chunk_size: usize,
    ) -> Result<bool, SourceSinkError<S::Error>> {
        self.record(execution, chunk_size)
    }

    fn window(&mut self, _count: usize) -> Option<&'w mut [MaybeUninit<SourceTraceRow>]> {
        None
    }

    #[expect(clippy::expect_used)]
    fn complete(
        &mut self,
        (ordinal, rows, second_words, calls): Replayed,
    ) -> Result<(), SourceSinkError<S::Error>> {
        let slot = ordinal - self.next_ordinal;
        if self.pending.len() <= slot {
            self.pending.resize_with(slot + 1, || None);
        }
        // Ordinals and first cycles are assigned in delivery order below.
        self.pending[slot] = Some(RecordedChunk::new(
            ordinal,
            rows.expect("streamed chunks are issued without a window"),
            second_words,
            calls,
        ));
        while let Some(chunk) = self.pending.front_mut().and_then(Option::take) {
            let _ = self.pending.pop_front();
            self.deliver(chunk)?;
        }
        Ok(())
    }

    fn delivered(&self) -> usize {
        self.next_ordinal
    }
}

impl SourceExecution {
    /// Runs the execution pass for at most `chunk_size` rows into owned rows
    /// and returns whether execution continues. Delivery assigns the chunk's
    /// ordinal and first cycle.
    fn record(
        &mut self,
        chunk_size: usize,
        record_precompiles: bool,
    ) -> Result<(RecordedChunk, bool), SourceExecutionError> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(chunk_size)
            .map_err(|_| TraceError::Backend("cannot reserve source chunk rows"))?;
        let mut second_words = Vec::new();
        let mut calls = CallRecords::new(record_precompiles);
        let more = self.program.run_steps(
            &mut self.cpu,
            &mut self.dimensions,
            RowSink::WithSecondWords {
                rows: &mut rows,
                second_words: &mut second_words,
                calls: &mut calls,
            },
            Some(chunk_size),
        )?;
        Ok((RecordedChunk::new(0, rows, second_words, calls), more))
    }

    #[inline(never)]
    pub(super) fn run_parallel(
        &mut self,
        capacity: usize,
        chunk_size: usize,
    ) -> Result<Vec<SourceTraceRow>, SourceExecutionError> {
        let mut rows = Vec::with_capacity(capacity);
        let mut storage = ContiguousRows {
            spare: rows.spare_capacity_mut(),
            written: 0,
            overflowed: false,
            overflow: Vec::new(),
            completed: 0,
        };
        self.schedule(&mut storage, chunk_size)
            .map_err(|error| match error {
                SourceSinkError::Trace(error) => error,
                SourceSinkError::Sink(never) => match never {},
            })?;
        let ContiguousRows {
            written,
            mut overflow,
            ..
        } = storage;
        // SAFETY: ContiguousRows handed out disjoint windows in order from the
        // start of the spare capacity, and `written` counts the execution pass's rows
        // in the first window and every replay window in full. schedule
        // returned Ok only after every issued replay completed and wrote its
        // window, and no execution pass error reached this set_len.
        unsafe { rows.set_len(written) };
        overflow.sort_unstable_by_key(|(index, _)| *index);
        for (_, extra) in overflow {
            rows.extend(extra);
        }
        Ok(rows)
    }

    /// The execution pass runs ahead and issues each later chunk to a scoped replay,
    /// with at most `2 * rayon::current_num_threads()` chunks of credit. At the
    /// limit it waits cooperatively for any completion. An execution pass error stops
    /// issuing; the chunks already issued are still completed in ordinal order
    /// before it is returned, so a storage error from an earlier chunk takes
    /// precedence. A storage error stops issuing and returns once the scope has
    /// joined the outstanding replays. A replay panic propagates when the scope
    /// joins. With storage that overlaps the execution pass, completions received
    /// below the limit are accepted on this thread while the next execution pass step
    /// runs as a scoped task, which may run on another worker. If no worker has
    /// claimed the step after a delivery, this thread runs it. The next chunk
    /// is issued once both are done. A storage error or replay failure during
    /// the step withdraws it if unclaimed, then joins the task.
    #[inline(never)]
    pub(super) fn schedule<'w, S: ChunkStorage<'w>>(
        &mut self,
        storage: &mut S,
        chunk_size: usize,
    ) -> Result<(), SourceSinkError<S::Error>> {
        if !storage.trace_log_first(self, chunk_size)? {
            return Ok(());
        }
        let create_worker = self.cpu.replay_workers();
        let program = Arc::clone(&self.program);
        let program = &*program;
        let (sender, receiver) = mpsc::channel();
        let receiver = Completions(receiver);
        let panicked = AtomicBool::new(false);
        let mut idle = Vec::new();
        let limit = 2 * rayon::current_num_threads();
        let mut start = Arc::new(ReplayCheckpoint::initial(self));
        let mut dirty = DirtyPages::new(
            start
                .ram_words
                .div_ceil(PAGE_WORDS as usize * u64::BITS as usize),
        );
        #[cfg(test)]
        let hook = self.schedule_hook.clone();
        rayon::in_place_scope(|scope| {
            let mut issued = 1;
            let last = loop {
                if panicked.load(Ordering::Acquire) {
                    return Ok(());
                }
                let rows_before = self.dimensions.trace_length;
                let cpu = &mut self.cpu;
                let dimensions = &mut self.dimensions;
                let marks = &mut dirty;
                let mut step = move || {
                    program.run_steps(
                        cpu,
                        dimensions,
                        RowSink::DiscardDirty(marks),
                        Some(chunk_size),
                    )
                };
                let first = if S::OVERLAPS_CENSUS {
                    receiver.0.try_iter().next()
                } else {
                    None
                };
                let stepped = match first {
                    None => step(),
                    Some(first) => {
                        // Deliver ready chunks on this thread while another
                        // worker runs the execution-pass step. Whichever thread claims
                        // the step first runs it, so this thread never waits on
                        // a step that has not started.
                        let step = Mutex::new(Some(step));
                        let claim = || step.lock().unwrap_or_else(PoisonError::into_inner).take();
                        // Joining the task on failure must not start the step.
                        let withdraw = || {
                            let _ = claim();
                            #[cfg(test)]
                            observe(&hook, ScheduleEvent::DeliveryStopped);
                        };
                        let (stepped_sender, stepped_receiver) = mpsc::channel();
                        #[cfg(test)]
                        let task_hook = &hook;
                        let accepted = rayon::in_place_scope(|inner| {
                            // The sender moves into the task, so an execution pass panic
                            // disconnects it.
                            inner.spawn(move |_| {
                                let step = claim();
                                #[cfg(test)]
                                observe(
                                    task_hook,
                                    match step {
                                        Some(_) => ScheduleEvent::StepClaimed { by_task: true },
                                        None => ScheduleEvent::StepUnclaimed,
                                    },
                                );
                                if let Some(mut step) = step {
                                    let stepped = step();
                                    #[cfg(test)]
                                    observe(task_hook, ScheduleEvent::StepFinished);
                                    let _ = stepped_sender.send(stepped);
                                }
                            });
                            #[cfg(test)]
                            observe(&hook, ScheduleEvent::StepSpawned);
                            // Deliver while the step runs elsewhere; once it has
                            // finished, or if no worker has claimed it, issue next.
                            let mut completion = first;
                            loop {
                                let Ok(accepted) = completion else {
                                    withdraw();
                                    return Ok(None);
                                };
                                let replayed = accepted.reclaim(&mut idle);
                                #[cfg(test)]
                                observe(&hook, ScheduleEvent::Received(replayed.0));
                                if let Err(error) = storage.complete(replayed) {
                                    withdraw();
                                    return Err(error);
                                }
                                if let Ok(stepped) = stepped_receiver.try_recv() {
                                    return Ok(Some(stepped));
                                }
                                if let Some(mut step) = claim() {
                                    #[cfg(test)]
                                    observe(&hook, ScheduleEvent::StepClaimed { by_task: false });
                                    let stepped = step();
                                    #[cfg(test)]
                                    observe(&hook, ScheduleEvent::StepFinished);
                                    return Ok(Some(stepped));
                                }
                                if let Some(next) = receiver.0.try_iter().next() {
                                    completion = next;
                                } else {
                                    #[cfg(test)]
                                    observe(&hook, ScheduleEvent::AwaitingStep);
                                    // After an execution pass panic the scope rethrows it.
                                    return Ok(stepped_receiver.recv().ok());
                                }
                            }
                        });
                        match accepted {
                            Ok(Some(stepped)) => stepped,
                            // Scope exit joins workers and propagates the original panic.
                            Ok(None) => return Ok(()),
                            Err(error) => return Err(error),
                        }
                    }
                };
                let more = match stepped {
                    Ok(more) => more,
                    Err(error) => break Err(error),
                };
                if panicked.load(Ordering::Acquire) {
                    // Scope exit joins workers and propagates the original panic.
                    return Ok(());
                }
                let count = self.dimensions.trace_length - rows_before;
                let window = storage.window(count);
                if !more {
                    break Ok((count, window));
                }
                let end = Arc::new(start.advance(self, &dirty.pages));
                dirty.clear();
                Replay {
                    index: issued,
                    start,
                    end: EndBoundary::Version(Arc::clone(&end)),
                    count,
                    first_cycle: rows_before,
                    window,
                    record_precompiles: storage.record_precompiles(),
                    #[cfg(test)]
                    hook: hook.clone(),
                }
                .spawn(
                    scope,
                    program,
                    idle.pop(),
                    &create_worker,
                    sender.clone(),
                    &panicked,
                );
                #[cfg(test)]
                observe(&hook, ScheduleEvent::Issued(issued));
                issued += 1;
                loop {
                    let below_limit = issued - storage.delivered() < limit;
                    if below_limit && S::OVERLAPS_CENSUS {
                        // Ready chunks are delivered during the next execution pass step.
                        break;
                    }
                    let completion = if let Some(completion) = receiver.0.try_iter().next() {
                        completion
                    } else if below_limit {
                        break;
                    } else {
                        #[cfg(test)]
                        observe(&hook, ScheduleEvent::Waiting);
                        receiver.wait()
                    };
                    let Ok(completion) = completion else {
                        return Ok(());
                    };
                    let replayed = completion.reclaim(&mut idle);
                    #[cfg(test)]
                    observe(&hook, ScheduleEvent::Received(replayed.0));
                    storage.complete(replayed)?;
                }
                start = end;
            };
            let execute_observed = match last {
                Ok((count, window)) => {
                    Replay {
                        index: issued,
                        start,
                        end: EndBoundary::Final {
                            boundary: Box::new(SourceCheckpoint::capture(&self.cpu)),
                            memory: &self.cpu.ram.data,
                        },
                        count,
                        first_cycle: self.dimensions.trace_length - count,
                        window,
                        record_precompiles: storage.record_precompiles(),
                        #[cfg(test)]
                        hook: hook.clone(),
                    }
                    .spawn(
                        scope,
                        program,
                        idle.pop(),
                        &create_worker,
                        sender.clone(),
                        &panicked,
                    );
                    #[cfg(test)]
                    observe(&hook, ScheduleEvent::Issued(issued));
                    issued += 1;
                    Ok(())
                }
                Err(error) => {
                    #[cfg(test)]
                    observe(&hook, ScheduleEvent::ExecutionStopped);
                    Err(error)
                }
            };
            // Completions are accepted on arrival and storage delivers its ready prefix, so an
            // undelivered chunk means a replay is outstanding for `wait`.
            while storage.delivered() < issued {
                #[cfg(test)]
                observe(&hook, ScheduleEvent::Waiting);
                let Ok(completion) = receiver.wait() else {
                    return Ok(());
                };
                let replayed = completion.reclaim(&mut idle);
                #[cfg(test)]
                observe(&hook, ScheduleEvent::Received(replayed.0));
                storage.complete(replayed)?;
            }
            execute_observed
                .map_err(|error| SourceSinkError::Trace(SourceExecutionError::Source(error)))
        })
    }
}

#[cfg(test)]
// The barriers synchronize workers without electing a leader.
#[expect(unused_results)]
mod scheduling_tests;
