use std::{convert::Infallible, error::Error};

use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{
    GfPairWords, PortCounts, PortCycle, SecondWord, SourceExecutionError, SourceTraceRow,
};
use jolt_program::execution::ExecutionDimensions;

/// Rows `first_cycle..first_cycle + rows.len()` of a source trace. Ordinals
/// start at zero and are consecutive. Every chunk is nonempty, and all but the
/// last end at the first instruction boundary at or after the tracer's fixed
/// chunk length. Second-word records name the straddling rows in this interval
/// by absolute source-row index.
#[derive(Debug)]
pub struct SourceChunk {
    pub ordinal: usize,
    pub first_cycle: usize,
    pub rows: Vec<SourceTraceRow>,
    pub second_words: Vec<SecondWord>,
    pub gf_pairs: Vec<GfPairWords>,
}

/// Consumer of the ordered chunks of `SourceTracerBackend::trace_into`.
///
/// `push` runs synchronously on the thread that called `trace_into`, in strict
/// ordinal order. It may use Rayon but must not wait for a later chunk. While
/// it runs, the chunk counts toward the tracer's staging budget of
/// `2 * rayon::current_num_threads()` issued but undelivered chunks. With a
/// streaming window, the execution pass instead records at most three chunks
/// past the one being pushed: two queued and one in progress.
///
/// `finish` is called once, only after tracing succeeded and every chunk was
/// pushed. A trace error, a `push` error or a replay panic ends tracing without
/// `finish`; chunks pushed before then are not withdrawn.
pub trait SourceChunkSink {
    type Output;
    type Error: Error + Send + Sync + 'static;

    const RECORD_PRECOMPILES: bool = false;

    /// Selects precompile record capture for this execution.
    fn record_precompiles(&self) -> bool {
        Self::RECORD_PRECOMPILES
    }

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error>;

    /// Receives the fixture's ordered port calls and counts through this chunk.
    /// A scalar-only consumer can use the default implementation.
    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        _ports: Vec<PortCycle>,
        _counts: PortCounts,
    ) -> Result<(), Self::Error> {
        self.push(chunk)
    }

    /// Delivers live precompile records with cycles in source row order.
    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        _records: ExecutionRecords,
    ) -> Result<(), Self::Error> {
        match ports {
            Some((ports, counts)) => self.push_with_ports(chunk, ports, counts),
            None => self.push(chunk),
        }
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self::Output, Self::Error>;
}

/// Failure of `trace_into`. On every Rayon pool size the result is the one a
/// serial execution reaches first: a `push` error for chunk `k` takes
/// precedence over a trace error in a later chunk, and a trace error in chunk
/// `k` is returned after chunks before `k` were pushed and none after.
#[derive(Debug, thiserror::Error)]
pub enum SourceSinkError<E> {
    #[error(transparent)]
    Trace(SourceExecutionError),
    #[error(transparent)]
    Sink(E),
}

pub(super) struct CollectRows {
    rows: Vec<SourceTraceRow>,
    second_words: Vec<SecondWord>,
}

impl CollectRows {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            rows: Vec::with_capacity(capacity),
            second_words: Vec::new(),
        }
    }
}

impl SourceChunkSink for CollectRows {
    type Output = (Vec<SourceTraceRow>, Vec<SecondWord>);
    type Error = Infallible;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Infallible> {
        self.rows.extend(chunk.rows);
        self.second_words.extend(chunk.second_words);
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self::Output, Infallible> {
        Ok((self.rows, self.second_words))
    }
}
