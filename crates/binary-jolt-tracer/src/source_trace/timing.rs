use super::{SourceChunk, SourceChunkSink};
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{PortCounts, PortCycle};
use jolt_program::execution::ExecutionDimensions;

use std::{
    cell::RefCell,
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};

/// Wall stamps bracket the source scheduler, including synchronous sink calls.
/// Sink walls can overlap worker replay and are not disjoint CPU durations.
#[derive(Clone, Debug, Default)]
pub struct SourceMeasurements {
    pub source_started: Option<Instant>,
    pub source_done: Option<Instant>,
    pub source_call_done: Option<Instant>,
    pub instruction_visits: u64,
    pub rows_emitted: u64,
    pub source_row_bytes_produced: u64,
    /// Number of ordered source chunks passed to the sink.
    pub sink_chunks: u64,
    /// Largest source-row count of one chunk passed to the sink.
    pub max_sink_rows: u64,
    pub sink_push_ns: u64,
    pub sink_finish_ns: u64,
}

pub(super) type Shared = Arc<Mutex<SourceMeasurements>>;
thread_local! { static ACTIVE: RefCell<Option<Shared>> = const { RefCell::new(None) }; }

pub(super) fn current() -> Option<Shared> {
    ACTIVE.with(|active| active.borrow().clone())
}

// The program and sink share an optional measurement handle.
#[expect(clippy::ref_option)]
pub(super) fn update(shared: &Option<Shared>, update: impl FnOnce(&mut SourceMeasurements)) {
    if let Some(shared) = shared {
        update(&mut shared.lock().unwrap_or_else(PoisonError::into_inner));
    }
}

/// Captures a source call on this thread, including its Rayon replay workers.
/// Nested measurements restore their caller's observer, including on unwind.
pub fn measure_source<R>(run: impl FnOnce() -> R) -> (R, SourceMeasurements) {
    struct Restore(Option<Shared>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.with(|active| *active.borrow_mut() = self.0.take());
        }
    }
    let shared = Arc::new(Mutex::new(SourceMeasurements::default()));
    let _restore = Restore(ACTIVE.with(|active| active.replace(Some(shared.clone()))));
    let result = run();
    let measurements = shared
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    (result, measurements)
}

pub(super) struct TimedSink<S> {
    pub(super) sink: S,
    pub(super) measurements: Option<Shared>,
}

impl<S: SourceChunkSink> SourceChunkSink for TimedSink<S> {
    type Output = S::Output;
    type Error = S::Error;

    fn record_precompiles(&self) -> bool {
        self.sink.record_precompiles()
    }
    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        self.measure_push(chunk, |sink, chunk| sink.push(chunk))
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        counts: PortCounts,
    ) -> Result<(), Self::Error> {
        self.measure_push(chunk, |sink, chunk| {
            sink.push_with_ports(chunk, ports, counts)
        })
    }

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), Self::Error> {
        self.measure_push(chunk, |sink, chunk| {
            sink.push_with_records(chunk, ports, records)
        })
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self::Output, Self::Error> {
        let started = Instant::now();
        let result = self.sink.finish(dimensions);
        update(&self.measurements, |m| {
            m.sink_finish_ns += started.elapsed().as_nanos() as u64;
        });
        result
    }
}

impl<S: SourceChunkSink> TimedSink<S> {
    fn measure_push(
        &mut self,
        chunk: SourceChunk,
        push: impl FnOnce(&mut S, SourceChunk) -> Result<(), S::Error>,
    ) -> Result<(), S::Error> {
        let started = Instant::now();
        let rows = chunk.rows.len() as u64;
        let result = push(&mut self.sink, chunk);
        update(&self.measurements, |m| {
            m.sink_chunks += 1;
            m.max_sink_rows = m.max_sink_rows.max(rows);
            m.sink_push_ns += started.elapsed().as_nanos() as u64;
        });
        result
    }
}
