use std::{
    any::Any,
    num::NonZeroUsize,
    panic::AssertUnwindSafe,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
        Arc, Barrier, Condvar, Mutex, PoisonError,
    },
    time::Duration,
};

use binary_jolt_isa::{DecodeMode, SourceExecutionError, SourceTraceError};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs, TraceOutput};
use jolt_riscv::{SourceInstructionKind as Kind, JOLT_SUCCESS_WORD, RV64I};
use rayon::{
    iter::{IntoParallelRefIterator, ParallelIterator},
    ThreadPoolBuilder,
};

use super::{
    EndBoundary, Replay, ReplayCheckpoint, ScheduleEvent, ScheduleHook, SourceCheckpoint,
    SourceExecution,
};
use crate::source_trace::{
    tests::{ordered_rows, Collect, Rejected},
    SourceChunk, SourceChunkSink, SourceSinkError, SourceTracerBackend,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const ENTRY: u64 = 0x8000_0000;
const NOP: u32 = 0x0000_0013;
const HALT: u32 = JOLT_SUCCESS_WORD;
const ECALL: u32 = 0x0000_0073;
const SMALL_CHUNK: usize = 3;

fn inputs() -> TraceInputs {
    TraceInputs::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        MemoryConfig {
            program_size: Some(0x1000),
            heap_size: 0x2000,
            stack_size: 0x1000,
            ..MemoryConfig::default()
        },
    )
}

fn program(words: &[u32]) -> JoltProgram {
    JoltProgram::from_elf_bytes_with_profile(build_elf64(words, &[], StrtabOrder::GnuLd), RV64I)
}

/// `rows` NOPs and a halt: row `i` is at `ENTRY + 4 * i`.
fn nops(rows: usize) -> JoltProgram {
    let mut words = vec![NOP; rows];
    words.push(HALT);
    program(&words)
}

type Outcome = Result<TraceOutput<ExecutionDimensions>, SourceSinkError<Rejected>>;

/// The outcome, or the payload if streaming panicked; the pushed chunks;
/// and the number of `finish` calls.
type Driven = (
    Result<Outcome, Box<dyn Any + Send>>,
    Vec<SourceChunk>,
    usize,
);

type PushHook = Arc<dyn Fn(usize) + Send + Sync>;

/// The outcome, the pushed chunks and the number of `finish` calls.
type Streamed = (Outcome, Vec<SourceChunk>, usize);

/// Streams on a detached driver thread, so a scheduler that stops making
/// progress fails the test after 10 s instead of hanging it. The driver
/// streams on a pool of `threads` workers, or from outside any pool with
/// `None`.
fn drive(
    threads: Option<usize>,
    program: &JoltProgram,
    hook: Option<ScheduleHook>,
    reject: Option<usize>,
    on_push: Option<PushHook>,
) -> Driven {
    let backend = SourceTracerBackend::with_chunk_size(0, SMALL_CHUNK);
    drive_backend(backend, threads, program, hook, reject, on_push)
}

fn drive_backend(
    backend: SourceTracerBackend,
    threads: Option<usize>,
    program: &JoltProgram,
    hook: Option<ScheduleHook>,
    reject: Option<usize>,
    on_push: Option<PushHook>,
) -> Driven {
    let program = program.clone();
    let (sender, receiver) = mpsc::channel();
    let driver = std::thread::spawn(move || {
        let mut log = Vec::new();
        let mut finished = 0;
        let run = || {
            let mut execution =
                SourceExecution::new(&program, inputs(), DecodeMode::Strict).unwrap();
            execution.schedule_hook = hook;
            backend.stream(
                execution,
                Collect {
                    log: &mut log,
                    reject,
                    finished: &mut finished,
                    on_push: on_push.as_deref(),
                },
                false,
            )
        };
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| match threads {
            Some(threads) => ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(run),
            None => run(),
        }));
        // After a timeout the receiver is gone.
        let _ = sender.send((outcome, log, finished));
    });
    match receiver.recv_timeout(Duration::from_secs(10)) {
        Ok(driven) => driven,
        Err(RecvTimeoutError::Timeout) => panic!("stream did not finish within 10 s"),
        Err(RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(driver.join().unwrap_err())
        }
    }
}

/// `drive` on a pool of `threads` workers, resuming a streaming panic.
fn stream(
    threads: usize,
    program: &JoltProgram,
    hook: Option<ScheduleHook>,
    reject: Option<usize>,
) -> Streamed {
    let (outcome, chunks, finished) = drive(Some(threads), program, hook, reject, None);
    match outcome {
        Ok(outcome) => (outcome, chunks, finished),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// `stream` through the scheduler and through a `SMALL_CHUNK` streaming
/// window, which records ahead of the push on more than one worker.
fn stream_both(threads: usize, program: &JoltProgram, reject: Option<usize>) -> [Streamed; 2] {
    let window =
        SourceTracerBackend::default().with_streaming_rows(NonZeroUsize::new(SMALL_CHUNK).unwrap());
    let (outcome, chunks, finished) =
        drive_backend(window, Some(threads), program, None, reject, None);
    let outcome = outcome.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    [
        stream(threads, program, None, reject),
        (outcome, chunks, finished),
    ]
}

fn assert_nop_rows(chunks: &[SourceChunk], rows: usize) {
    let streamed = ordered_rows(chunks, SMALL_CHUNK);
    assert_eq!(streamed.len(), rows);
    for (cycle, row) in streamed.iter().enumerate() {
        assert_eq!(row.pc(), ENTRY + 4 * cycle as u64);
    }
}

fn ordinals(chunks: &[SourceChunk]) -> Vec<usize> {
    chunks.iter().map(|chunk| chunk.ordinal).collect()
}

/// Scheduler events in the order they were observed. A hook that waits
/// here blocks the thread that `ScheduleEvent` documents for its event;
/// the timeout only turns a deadlock into a failure.
#[derive(Default)]
struct Events {
    log: Mutex<Vec<ScheduleEvent>>,
    changed: Condvar,
}

impl Events {
    /// Tolerates a poisoned log: a replay's failure is recorded while it
    /// unwinds, where a second panic would abort.
    fn record(&self, event: ScheduleEvent) {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event);
        self.changed.notify_all();
    }

    fn wait_until(&self, done: impl Fn(&[ScheduleEvent]) -> bool) {
        let log = self.log.lock().unwrap();
        let timed_out = self
            .changed
            .wait_timeout_while(log, Duration::from_secs(10), |log| !done(log))
            .unwrap()
            .1
            .timed_out();
        assert!(!timed_out);
    }

    fn snapshot(&self) -> Vec<ScheduleEvent> {
        self.log.lock().unwrap().clone()
    }

    /// A hook that records every event and then runs `react` on it.
    fn hook(
        self: &Arc<Self>,
        react: impl Fn(&Self, ScheduleEvent) + Send + Sync + 'static,
    ) -> ScheduleHook {
        let events = Arc::clone(self);
        Arc::new(move |event| {
            events.record(event);
            react(&events, event);
        })
    }
}

fn position(log: &[ScheduleEvent], event: ScheduleEvent) -> Option<usize> {
    log.iter().position(|logged| *logged == event)
}

/// A one-shot signal; `wait` times out like `Events::wait_until`.
#[derive(Default)]
struct Flag {
    raised: Mutex<bool>,
    changed: Condvar,
}

impl Flag {
    fn raise(&self) {
        *self.raised.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.changed.notify_all();
    }

    fn wait(&self) {
        let raised = self.raised.lock().unwrap();
        let timed_out = self
            .changed
            .wait_timeout_while(raised, Duration::from_secs(10), |raised| !*raised)
            .unwrap()
            .1
            .timed_out();
        assert!(!timed_out);
    }
}

/// Raises its flag when dropped, so a panic raises it while unwinding.
struct RaiseOnDrop<'a>(&'a Flag);

impl Drop for RaiseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.raise();
    }
}

fn count(log: &[ScheduleEvent], event: ScheduleEvent) -> usize {
    log.iter().filter(|logged| **logged == event).count()
}

/// Each event occurs, and their first occurrences are in this order.
fn assert_order(log: &[ScheduleEvent], events: &[ScheduleEvent]) {
    let positions: Vec<_> = events
        .iter()
        .map(|event| position(log, *event).unwrap_or_else(|| panic!("no {event:?} in {log:?}")))
        .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "{events:?} out of order in {log:?}"
    );
}

const BY_TASK: ScheduleEvent = ScheduleEvent::StepClaimed { by_task: true };
const BY_CALLER: ScheduleEvent = ScheduleEvent::StepClaimed { by_task: false };

/// When the stream returned, every issued replay had sent its completion or
/// failure and every execution-pass step task had run, and no step was claimed
/// twice.
fn assert_joined(log: &[ScheduleEvent]) {
    for event in log {
        if let ScheduleEvent::Issued(ordinal) = event {
            assert!(log.contains(&ScheduleEvent::Sent(*ordinal)), "{log:?}");
        }
    }
    let spawned = count(log, ScheduleEvent::StepSpawned);
    let by_task = count(log, BY_TASK);
    assert_eq!(by_task + count(log, ScheduleEvent::StepUnclaimed), spawned);
    assert!(by_task + count(log, BY_CALLER) <= spawned);
}

/// `assert_joined`, and every spawned execution pass step was claimed and finished.
fn assert_claimed_once(log: &[ScheduleEvent]) {
    assert_joined(log);
    let spawned = count(log, ScheduleEvent::StepSpawned);
    assert_eq!(count(log, BY_TASK) + count(log, BY_CALLER), spawned);
    assert_eq!(count(log, ScheduleEvent::StepFinished), spawned);
}

/// Chunk 1's completion is ready when chunk 2's execution pass step is spawned,
/// and the calling thread pushes chunk 1 only after a worker has claimed
/// that step, which then waits for `release`.
fn claimed_by_a_worker(
    release: ScheduleEvent,
) -> impl Fn(&Events, ScheduleEvent) + Send + Sync + 'static {
    move |events: &Events, event: ScheduleEvent| match event {
        ScheduleEvent::Issued(1) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Sent(1)));
        }
        ScheduleEvent::Received(1) => events.wait_until(|log| log.contains(&BY_TASK)),
        BY_TASK => events.wait_until(|log| log.contains(&release)),
        _ => {}
    }
}

/// Chunk 1's completion is ready when chunk 4's execution pass step is spawned,
/// while replays 2 and 3 hold both other workers until that step finished
/// or its task ran. Thieves take the older replays first, so the task
/// stays queued on the calling thread.
fn unclaimed_by_any_worker() -> impl Fn(&Events, ScheduleEvent) + Send + Sync + 'static {
    |events: &Events, event: ScheduleEvent| match event {
        ScheduleEvent::Replayed(1) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Issued(3)));
        }
        ScheduleEvent::Issued(3) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Sent(1)));
        }
        ScheduleEvent::Replayed(2 | 3) => events.wait_until(|log| {
            log.contains(&ScheduleEvent::StepUnclaimed)
                || log.contains(&ScheduleEvent::StepFinished)
        }),
        _ => {}
    }
}

fn received(log: &[ScheduleEvent]) -> Vec<usize> {
    log.iter()
        .filter_map(|event| match event {
            ScheduleEvent::Received(ordinal) => Some(*ordinal),
            _ => None,
        })
        .collect()
}

#[test]
fn concurrent_trace_logs_share_two_rayon_workers() {
    let (sender, receiver) = mpsc::channel();
    let driver = std::thread::spawn(move || {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let barrier = Barrier::new(2);
        let mut words = vec![0x0000_0013; 48];
        words.push(HALT);
        let program = JoltProgram::from_elf_bytes_with_profile(
            build_elf64(&words, &[], StrtabOrder::GnuLd),
            RV64I,
        );
        let inputs = TraceInputs::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            MemoryConfig {
                program_size: Some(0x1000),
                heap_size: 0x2000,
                stack_size: 0x1000,
                ..MemoryConfig::default()
            },
        );
        let trace = |capacity| {
            assert!(rayon::current_thread_index().is_some());
            barrier.wait();
            SourceTracerBackend::with_chunk_size(capacity, 3)
                .trace(&program, inputs.clone())
                .unwrap()
                .trace
                .len()
        };
        let lengths = pool.install(|| rayon::join(|| trace(48), || trace(0)));
        sender.send(lengths).unwrap();
    });
    let lengths = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
    driver.join().unwrap();
    assert_eq!(lengths, (48, 48));
}

#[test]
fn replay_panic_wakes_trace_log_and_preserves_original_payload() {
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(&[HALT], &[], StrtabOrder::GnuLd),
        RV64I,
    );
    let inputs = TraceInputs::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        MemoryConfig {
            program_size: Some(0x1000),
            heap_size: 0x2000,
            stack_size: 0x1000,
            ..MemoryConfig::default()
        },
    );
    let execution = SourceExecution::new(&program, inputs, DecodeMode::Strict).unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let (sender, receiver) = mpsc::channel();
    let panicked = AtomicBool::new(false);
    let payload = Arc::new(());
    let original = Arc::clone(&payload);
    let mut notification = None;
    let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            Replay {
                index: 1,
                start: Arc::new(ReplayCheckpoint::initial(&execution)),
                end: EndBoundary::Final {
                    boundary: Box::new(SourceCheckpoint::capture(&execution.cpu)),
                    memory: &execution.cpu.ram.data,
                },
                count: 0,
                first_cycle: 0,
                window: None,
                record_precompiles: false,
                hook: None,
            }
            .spawn(
                scope,
                &execution.program,
                None,
                || std::panic::panic_any(payload),
                sender.clone(),
                &panicked,
            );
            notification = Some((
                receiver
                    .recv_timeout(Duration::from_secs(10))
                    .is_ok_and(|completion| completion.is_err()),
                panicked.load(Ordering::Acquire),
            ));
        });
    }))
    .unwrap_err();
    assert_eq!(notification, Some((true, true)));
    assert!(Arc::ptr_eq(
        panic.downcast_ref::<Arc<()>>().unwrap(),
        &original
    ));
}

#[test]
fn ram_only_divergence_beyond_trace_log_prefix_panics() {
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(&[HALT], &[], StrtabOrder::GnuLd),
        RV64I,
    );
    let inputs = TraceInputs::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        MemoryConfig {
            program_size: Some(0x1000),
            heap_size: 0x2000,
            stack_size: 0x1000,
            ..MemoryConfig::default()
        },
    );
    let execution = SourceExecution::new(&program, inputs, DecodeMode::Strict).unwrap();
    let snapshot = ReplayCheckpoint::initial(&execution);
    let mut worker = execution.cpu.replay_workers()();
    snapshot.install(&mut worker);
    snapshot
        .boundary
        .check(&worker, 7, snapshot.ram.nonzero_words(), snapshot.ram_words);
    let word = snapshot.touched + 1;
    assert!(word < snapshot.ram_words);
    let address = RAM_START_ADDRESS + word as u64 * 8;
    worker.ram.store_doubleword_raw(address, 0x1234);
    assert!(snapshot.boundary.diff_vs_cpu(&worker).is_none());
    let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
        snapshot
            .boundary
            .check(&worker, 7, snapshot.ram.nonzero_words(), snapshot.ram_words);
    }))
    .unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();
    assert!(message.contains(&format!(
        "source chunk 7: replay diverged from the execution pass: RAM at {address:#x}: 0x0 vs 0x1234"
    )));
    snapshot.install(&mut worker);
    let (image, touched) = worker.ram.data.flat_parts();
    assert_eq!(image.len(), snapshot.ram_words);
    assert_eq!(touched, snapshot.touched);
    assert_eq!(image[word], 0);
}

// keep: (b) replay workers restore observed output without reserving unused space or tracking calls.
#[test]
fn replay_restores_outputs_without_tracking_call_frames() {
    let jal_link_to_halt = 0x0040_00ef;
    let program = program(&[jal_link_to_halt, HALT]);
    let mut execution = SourceExecution::new(&program, inputs(), DecodeMode::Strict).unwrap();
    let device = &mut execution.cpu.ram.jolt_device;
    device.store(device.memory_layout.output_start, 17);
    let configured_output = device.memory_layout.max_output_size as usize;
    let seed = execution.cpu.ram.replay_seed();
    assert_eq!(seed.jolt_device.outputs.capacity(), 0);
    let worker = execution.cpu.replay_workers()();
    assert_eq!(worker.ram.jolt_device.outputs.capacity(), 0);

    let start = Arc::new(ReplayCheckpoint::initial(&execution));
    let mut rows = Vec::new();
    let _ = execution.step(&mut rows).unwrap();
    assert_eq!(execution.cpu.get_call_stack().len(), 1);
    let completed = Replay {
        index: 1,
        start,
        end: EndBoundary::Final {
            boundary: Box::new(SourceCheckpoint::capture(&execution.cpu)),
            memory: &execution.cpu.ram.data,
        },
        count: 1,
        first_cycle: 0,
        window: None,
        record_precompiles: false,
        hook: None,
    }
    .run(&execution.program, worker);

    let worker = completed.worker;
    assert_eq!(completed.rows.unwrap(), rows);
    assert_eq!(worker.ram.jolt_device.outputs, [17]);
    assert!(worker.ram.jolt_device.outputs.capacity() < configured_output);
    assert!(worker.get_call_stack().is_empty());
}

#[test]
fn streaming_credit_blocks_issue_while_completed_chunks_wait_for_the_earliest() {
    // Two threads give 4 credits. The execution pass delivers chunk zero and issues
    // 1 to 4; a fifth needs the credit of chunk 1, which is held. The calling
    // thread runs queued replays LIFO and the other worker steals FIFO, so
    // replay 1 runs on that worker; 2 to 4 send after it reaches its hook.
    let events = Arc::new(Events::default());
    let held = Arc::new(Mutex::new(None));
    let hook = {
        let held = Arc::clone(&held);
        events.hook(move |events, event| match event {
            ScheduleEvent::Replayed(1) => {
                events.wait_until(|log| {
                    let last = (2..=4)
                        .map(|ordinal| position(log, ScheduleEvent::Received(ordinal)))
                        .collect::<Option<Vec<_>>>();
                    last.and_then(|last| last.into_iter().max())
                        .is_some_and(|last| log[last..].contains(&ScheduleEvent::Waiting))
                });
                *held.lock().unwrap() = Some(events.snapshot());
            }
            ScheduleEvent::Replayed(2..=4) => {
                events.wait_until(|log| log.contains(&ScheduleEvent::Replayed(1)));
            }
            _ => {}
        })
    };
    let (result, chunks, finished) = stream(2, &nops(40), Some(hook), None);
    assert_eq!(result.unwrap().trace.trace_length, 40);
    assert_nop_rows(&chunks, 40);
    assert_eq!(finished, 1);
    // Chunks 2 to 4 were received and undelivered behind chunk 1, and the
    // execution pass waited, with no fifth chunk issued, for chunk 1 alone.
    let held = held.lock().unwrap().take().unwrap();
    let issued: Vec<_> = held
        .iter()
        .filter_map(|event| match event {
            ScheduleEvent::Issued(ordinal) => Some(*ordinal),
            _ => None,
        })
        .collect();
    assert_eq!(issued, [1, 2, 3, 4]);
    let mut early = received(&held);
    early.sort_unstable();
    assert_eq!(early, [2, 3, 4]);
}

#[test]
fn streaming_delivers_reverse_completions_in_ordinal_order() {
    // Two threads give 4 credits. The calling thread runs queued replays
    // LIFO and the other worker steals FIFO, so replay 1 runs on that
    // worker and the execution pass runs 4, 3 and 2 in turn. Each of replays 1 to 3
    // sends only after the execution pass received its successor; the channel is
    // FIFO, so receipt order is completion order.
    let events = Arc::new(Events::default());
    let hook = events.hook(|events, event| {
        if let ScheduleEvent::Replayed(ordinal @ 1..=3) = event {
            events.wait_until(|log| log.contains(&ScheduleEvent::Received(ordinal + 1)));
        }
    });
    let (result, chunks, finished) = stream(2, &nops(40), Some(hook), None);
    assert_eq!(result.unwrap().trace.trace_length, 40);
    assert_nop_rows(&chunks, 40);
    assert_eq!(finished, 1);
    let received = received(&events.snapshot());
    assert_eq!(received[..4], [4, 3, 2, 1]);
    let mut all = received;
    all.sort_unstable();
    assert_eq!(all, (1..chunks.len()).collect::<Vec<_>>());
}

#[test]
fn an_earlier_sink_error_received_in_the_trace_log_error_drain_wins() {
    // The ECALL is cycle 9, the first of chunk 3. Three threads give 6
    // credits, so the execution pass never waits before its error, and replay 2
    // sends only once the execution pass has stopped.
    let mut words = vec![NOP; 9];
    words.extend([ECALL, HALT]);
    let events = Arc::new(Events::default());
    let hook = events.hook(|events, event| {
        if event == ScheduleEvent::Replayed(2) {
            events.wait_until(|log| log.contains(&ScheduleEvent::ExecutionStopped));
        }
    });
    let (result, chunks, finished) = stream(3, &program(&words), Some(hook), Some(2));
    assert!(matches!(result, Err(SourceSinkError::Sink(Rejected(2)))));
    assert_eq!(ordinals(&chunks), [0, 1]);
    assert_nop_rows(&chunks, 6);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    let stopped = position(&log, ScheduleEvent::ExecutionStopped).unwrap();
    let received = position(&log, ScheduleEvent::Received(2)).unwrap();
    assert!(stopped < received);
}

#[test]
fn sink_errors_stop_at_the_same_ordinal_on_every_pool_and_window() {
    for reject in [0, 1, 5, 13] {
        for (result, chunks, finished) in [1, 3]
            .into_iter()
            .flat_map(|threads| stream_both(threads, &nops(40), Some(reject)))
        {
            assert!(
                matches!(result, Err(SourceSinkError::Sink(Rejected(ordinal))) if ordinal == reject)
            );
            assert_eq!(ordinals(&chunks), (0..reject).collect::<Vec<_>>());
            assert_eq!(finished, 0);
        }
    }
}

#[test]
fn a_sink_error_stops_a_recording_thread_that_waits_to_send() {
    // While chunk 1's push stalls, the recording thread fills the queue and
    // waits to send the next chunk.
    let on_push: PushHook = Arc::new(|ordinal| {
        if ordinal == 1 {
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    let window =
        SourceTracerBackend::default().with_streaming_rows(NonZeroUsize::new(SMALL_CHUNK).unwrap());
    let (outcome, chunks, finished) =
        drive_backend(window, Some(3), &nops(40), None, Some(1), Some(on_push));
    assert!(matches!(
        outcome.unwrap(),
        Err(SourceSinkError::Sink(Rejected(1)))
    ));
    assert_eq!(ordinals(&chunks), [0]);
    assert_eq!(finished, 0);
}

#[test]
fn trace_errors_follow_earlier_chunks_and_yield_to_earlier_sink_errors() {
    // The ECALL is cycle 22, inside chunk 7.
    let mut words = vec![NOP; 22];
    words.extend([ECALL, HALT]);
    let program = program(&words);
    for (reject, pushed) in [(None, 7), (Some(4), 4), (Some(7), 7)] {
        for (result, chunks, finished) in [1, 3]
            .into_iter()
            .flat_map(|threads| stream_both(threads, &program, reject))
        {
            match reject {
                Some(ordinal) if ordinal < 7 => assert!(
                    matches!(result, Err(SourceSinkError::Sink(Rejected(found))) if found == ordinal)
                ),
                _ => assert!(matches!(
                    result,
                    Err(SourceSinkError::Trace(SourceExecutionError::Source(
                        SourceTraceError::UnsupportedInstruction { pc, kind: Kind::ECALL }
                    ))) if pc == ENTRY + 88
                )),
            }
            assert_eq!(ordinals(&chunks), (0..pushed).collect::<Vec<_>>());
            assert_nop_rows(&chunks, 3 * pushed);
            assert_eq!(finished, 0);
        }
    }
}

#[test]
fn streaming_replay_panic_propagates_its_payload_without_finishing() {
    let payload = Arc::new(());
    let original = Arc::clone(&payload);
    let hook: ScheduleHook = Arc::new(move |event| {
        if event == ScheduleEvent::Replayed(2) {
            std::panic::panic_any(Arc::clone(&payload));
        }
    });
    let (outcome, chunks, finished) = drive(Some(3), &nops(40), Some(hook), None, None);
    let Err(panic) = outcome else {
        panic!("streaming did not panic");
    };
    assert_eq!(finished, 0);
    assert!(Arc::ptr_eq(
        panic.downcast_ref::<Arc<()>>().unwrap(),
        &original
    ));
    assert!(chunks.len() <= 2);
    assert_eq!(ordinals(&chunks), (0..chunks.len()).collect::<Vec<_>>());
}

#[test]
fn a_push_overlaps_a_trace_log_step_claimed_by_another_worker() {
    let events = Arc::new(Events::default());
    let hook = events.hook(claimed_by_a_worker(ScheduleEvent::AwaitingStep));
    let (result, chunks, finished) = stream(3, &nops(40), Some(hook), None);
    assert_eq!(result.unwrap().trace.trace_length, 40);
    assert_nop_rows(&chunks, 40);
    assert_eq!(finished, 1);
    // Chunk 1 was pushed after the claim and before the step finished.
    let log = events.snapshot();
    assert_order(
        &log,
        &[
            BY_TASK,
            ScheduleEvent::AwaitingStep,
            ScheduleEvent::StepFinished,
        ],
    );
    assert_order(
        &log,
        &[ScheduleEvent::Received(1), ScheduleEvent::AwaitingStep],
    );
    assert_claimed_once(&log);
}

#[test]
fn a_sink_error_during_a_worker_run_trace_log_step_joins_the_step() {
    let events = Arc::new(Events::default());
    let hook = events.hook(claimed_by_a_worker(ScheduleEvent::DeliveryStopped));
    let (result, chunks, finished) = stream(3, &nops(40), Some(hook), Some(1));
    assert!(matches!(result, Err(SourceSinkError::Sink(Rejected(1)))));
    assert_eq!(ordinals(&chunks), [0]);
    assert_nop_rows(&chunks, 3);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(
        &log,
        &[
            BY_TASK,
            ScheduleEvent::DeliveryStopped,
            ScheduleEvent::StepFinished,
        ],
    );
    assert_order(
        &log,
        &[ScheduleEvent::Received(1), ScheduleEvent::DeliveryStopped],
    );
    assert_claimed_once(&log);
}

#[test]
fn a_sink_error_before_any_thread_claims_the_trace_log_step_withdraws_it() {
    let events = Arc::new(Events::default());
    let hook = events.hook(unclaimed_by_any_worker());
    let (result, chunks, finished) = stream(3, &nops(40), Some(hook), Some(1));
    assert!(matches!(result, Err(SourceSinkError::Sink(Rejected(1)))));
    assert_eq!(ordinals(&chunks), [0]);
    assert_nop_rows(&chunks, 3);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(
        &log,
        &[
            ScheduleEvent::StepSpawned,
            ScheduleEvent::Received(1),
            ScheduleEvent::DeliveryStopped,
            ScheduleEvent::StepUnclaimed,
        ],
    );
    assert!(
        !log.contains(&BY_TASK) && !log.contains(&BY_CALLER),
        "{log:?}"
    );
    assert!(!log.contains(&ScheduleEvent::StepFinished));
    assert_joined(&log);
}

#[test]
fn a_trace_error_from_a_worker_run_trace_log_step_follows_earlier_chunks() {
    // The ECALL is cycle 6, the first of chunk 2.
    let mut words = vec![NOP; 6];
    words.extend([ECALL, HALT]);
    let events = Arc::new(Events::default());
    let hook = events.hook(claimed_by_a_worker(ScheduleEvent::AwaitingStep));
    let (result, chunks, finished) = stream(3, &program(&words), Some(hook), None);
    assert!(matches!(
        result,
        Err(SourceSinkError::Trace(SourceExecutionError::Source(
            SourceTraceError::UnsupportedInstruction { pc, kind: Kind::ECALL }
        ))) if pc == ENTRY + 24
    ));
    assert_eq!(ordinals(&chunks), [0, 1]);
    assert_nop_rows(&chunks, 6);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(
        &log,
        &[
            BY_TASK,
            ScheduleEvent::AwaitingStep,
            ScheduleEvent::StepFinished,
            ScheduleEvent::ExecutionStopped,
        ],
    );
    assert_claimed_once(&log);
}

#[test]
fn a_trace_log_task_panic_propagates_its_payload_without_finishing() {
    // The panic is raised in the task after its claim, where a panicking
    // step would unwind; the calling thread is blocked on the task's result.
    let payload = Arc::new(());
    let original = Arc::clone(&payload);
    let events = Arc::new(Events::default());
    let forced = claimed_by_a_worker(ScheduleEvent::AwaitingStep);
    let hook = events.hook(move |events, event| {
        forced(events, event);
        if event == BY_TASK {
            std::panic::panic_any(Arc::clone(&payload));
        }
    });
    let (outcome, chunks, finished) = drive(Some(3), &nops(40), Some(hook), None, None);
    let Err(panic) = outcome else {
        panic!("streaming did not panic");
    };
    assert!(Arc::ptr_eq(
        panic.downcast_ref::<Arc<()>>().unwrap(),
        &original
    ));
    assert_eq!(ordinals(&chunks), [0, 1]);
    assert_nop_rows(&chunks, 6);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(&log, &[BY_TASK, ScheduleEvent::AwaitingStep]);
    assert!(!log.contains(&ScheduleEvent::StepFinished));
    assert_joined(&log);
}

#[test]
fn a_replay_failure_received_during_a_worker_run_trace_log_step_joins_the_step() {
    // Chunk 1's completion is ready when chunk 3's execution pass step is spawned;
    // replay 2 fails once a worker has claimed that step, and the calling
    // thread pushes chunk 1 only after the failure is in the channel.
    let payload = Arc::new(());
    let original = Arc::clone(&payload);
    let events = Arc::new(Events::default());
    let hook = events.hook(move |events, event| match event {
        ScheduleEvent::Replayed(1) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Issued(2)));
        }
        ScheduleEvent::Issued(2) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Sent(1)));
        }
        ScheduleEvent::Replayed(2) => {
            events.wait_until(|log| log.contains(&BY_TASK));
            std::panic::panic_any(Arc::clone(&payload));
        }
        ScheduleEvent::Received(1) => {
            events.wait_until(|log| log.contains(&ScheduleEvent::Sent(2)));
        }
        BY_TASK => events.wait_until(|log| log.contains(&ScheduleEvent::DeliveryStopped)),
        _ => {}
    });
    let (outcome, chunks, finished) = drive(Some(3), &nops(40), Some(hook), None, None);
    let Err(panic) = outcome else {
        panic!("streaming did not panic");
    };
    assert!(Arc::ptr_eq(
        panic.downcast_ref::<Arc<()>>().unwrap(),
        &original
    ));
    assert_eq!(ordinals(&chunks), [0, 1]);
    assert_nop_rows(&chunks, 6);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(
        &log,
        &[
            BY_TASK,
            ScheduleEvent::Sent(2),
            ScheduleEvent::DeliveryStopped,
            ScheduleEvent::StepFinished,
        ],
    );
    assert_order(
        &log,
        &[ScheduleEvent::Received(1), ScheduleEvent::DeliveryStopped],
    );
    assert_claimed_once(&log);
}

#[test]
fn a_sink_panic_during_a_worker_run_trace_log_step_propagates_its_payload() {
    // A worker claims chunk 2's step before chunk 1 is pushed and runs it
    // only once the push's panic is unwinding.
    let payload = Arc::new(());
    let original = Arc::clone(&payload);
    let unwound = Arc::new(Flag::default());
    let events = Arc::new(Events::default());
    let hook = events.hook({
        let unwound = Arc::clone(&unwound);
        move |events, event| match event {
            ScheduleEvent::Issued(1) => {
                events.wait_until(|log| log.contains(&ScheduleEvent::Sent(1)));
            }
            ScheduleEvent::Received(1) => events.wait_until(|log| log.contains(&BY_TASK)),
            BY_TASK => unwound.wait(),
            _ => {}
        }
    });
    let on_push: PushHook = Arc::new(move |ordinal| {
        if ordinal == 1 {
            let _raise = RaiseOnDrop(&unwound);
            std::panic::panic_any(Arc::clone(&payload));
        }
    });
    let (outcome, chunks, finished) = drive(Some(3), &nops(40), Some(hook), None, Some(on_push));
    let Err(panic) = outcome else {
        panic!("streaming did not panic");
    };
    assert!(Arc::ptr_eq(
        panic.downcast_ref::<Arc<()>>().unwrap(),
        &original
    ));
    assert_eq!(ordinals(&chunks), [0]);
    assert_nop_rows(&chunks, 3);
    assert_eq!(finished, 0);
    let log = events.snapshot();
    assert_order(&log, &[BY_TASK, ScheduleEvent::StepFinished]);
    assert!(log.contains(&ScheduleEvent::Received(1)));
    assert!(!log.contains(&ScheduleEvent::DeliveryStopped));
    assert_claimed_once(&log);
}

mod callers;
