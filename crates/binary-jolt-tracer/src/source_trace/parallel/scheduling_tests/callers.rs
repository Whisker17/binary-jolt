use super::*;

#[test]
fn the_calling_thread_runs_a_trace_log_step_no_worker_has_claimed() {
    let events = Arc::new(Events::default());
    let hook = events.hook(unclaimed_by_any_worker());
    let (result, chunks, finished) = stream(3, &nops(40), Some(hook), None);
    assert_eq!(result.unwrap().trace.trace_length, 40);
    assert_nop_rows(&chunks, 40);
    assert_eq!(finished, 1);
    let log = events.snapshot();
    let first_claim = log
        .iter()
        .find(|event| matches!(event, ScheduleEvent::StepClaimed { .. }));
    assert_eq!(first_claim, Some(&BY_CALLER));
    assert_order(
        &log,
        &[
            ScheduleEvent::StepSpawned,
            ScheduleEvent::Received(1),
            BY_CALLER,
            ScheduleEvent::StepFinished,
            ScheduleEvent::StepUnclaimed,
        ],
    );
    assert_claimed_once(&log);
}

#[test]
fn an_off_pool_caller_pushes_while_a_worker_runs_the_trace_log_step() {
    // Spawns from a thread outside any pool go to the global pool.
    let _ = ThreadPoolBuilder::new().num_threads(3).build_global();
    assert!(rayon::current_num_threads() > 1);
    let events = Arc::new(Events::default());
    let forced = claimed_by_a_worker(ScheduleEvent::AwaitingStep);
    let hook = events.hook(move |events, event| {
        if event == ScheduleEvent::Issued(1) {
            assert!(rayon::current_thread_index().is_none());
        }
        forced(events, event);
    });
    let (outcome, chunks, finished) = drive(None, &nops(40), Some(hook), None, None);
    let result = outcome.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    assert_eq!(result.unwrap().trace.trace_length, 40);
    assert_nop_rows(&chunks, 40);
    assert_eq!(finished, 1);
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

/// Counts rows with Rayon inside `push`, which runs on the calling thread.
struct ParallelCount(usize);

impl SourceChunkSink for ParallelCount {
    type Output = usize;
    type Error = Rejected;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Rejected> {
        self.0 += chunk
            .rows
            .par_iter()
            .filter(|row| row.pc() >= ENTRY)
            .count();
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<usize, Rejected> {
        assert_eq!(dimensions.trace_length, self.0);
        Ok(self.0)
    }
}

#[test]
fn concurrent_streaming_trace_logs_share_two_rayon_workers() {
    let (sender, receiver) = mpsc::channel();
    let driver = std::thread::spawn(move || {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let barrier = Barrier::new(2);
        let program = nops(49);
        let trace = || {
            assert!(rayon::current_thread_index().is_some());
            barrier.wait();
            SourceTracerBackend::with_chunk_size(0, SMALL_CHUNK)
                .trace_into(&program, inputs(), ParallelCount(0))
                .unwrap()
                .trace
        };
        let lengths = pool.install(|| rayon::join(trace, trace));
        sender.send(lengths).unwrap();
    });
    let lengths = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
    driver.join().unwrap();
    assert_eq!(lengths, (49, 49));
}
