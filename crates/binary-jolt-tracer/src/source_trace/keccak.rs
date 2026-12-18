use std::convert::Infallible;

use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{GfPairWords, PortCounts, PortCycle};

use super::*;

#[derive(Debug, Default)]
pub struct KeccakTrace {
    pub rows: Vec<SourceTraceRow>,
    pub second_words: Vec<SecondWord>,
    /// A port key's calls, one record per one-row port cycle.
    pub ports: Vec<PortCycle>,
    pub gf_pairs: Vec<GfPairWords>,
    /// Present when the tracer captured records, even if the trace has no calls.
    pub records: Option<ExecutionRecords>,
}

struct CollectKeccak(KeccakTrace);

impl SourceChunkSink for CollectKeccak {
    type Output = KeccakTrace;
    type Error = Infallible;

    const RECORD_PRECOMPILES: bool = true;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Infallible> {
        self.0.rows.extend(chunk.rows);
        self.0.second_words.extend(chunk.second_words);
        self.0.gf_pairs.extend(chunk.gf_pairs);
        Ok(())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Infallible> {
        self.0.ports.extend(ports);
        self.push(chunk)
    }

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), Infallible> {
        self.0.records.get_or_insert_default().append(records);
        match ports {
            Some((ports, counts)) => self.push_with_ports(chunk, ports, counts),
            None => self.push(chunk),
        }
    }

    fn finish(self, _: ExecutionDimensions) -> Result<KeccakTrace, Infallible> {
        Ok(self.0)
    }
}

impl SourceTracerBackend {
    /// Records complete calls atomically. This collects the chunks of
    /// `trace_into`, so it uses the same execution pass and replay scheduler.
    pub fn trace_keccak(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<KeccakTrace>, SourceExecutionError> {
        let trace = KeccakTrace {
            rows: Vec::with_capacity(self.row_capacity),
            records: Some(ExecutionRecords::default()),
            ..KeccakTrace::default()
        };
        self.trace_into(program, inputs, CollectKeccak(trace))
            .map_err(|error| match error {
                SourceSinkError::Trace(error) => error,
                SourceSinkError::Sink(never) => match never {},
            })
    }

    /// Observes source rows and straddling second words in order.
    pub fn execute_keccak_observed(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        mut observe_row: impl FnMut(usize, SourceTraceRow, Option<SecondWord>),
    ) -> Result<TraceOutput<()>, SourceExecutionError> {
        self.try_execute_keccak_observed_with_ports(
            program,
            inputs,
            |cycle, row, second| {
                observe_row(cycle, row, second);
                Ok(())
            },
            drop,
        )
    }

    /// Delivers each port record after observing its row, before stepping again.
    /// An error invalidates all earlier observations.
    pub fn try_execute_keccak_observed_with_ports(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        observe_row: impl FnMut(
            usize,
            SourceTraceRow,
            Option<SecondWord>,
        ) -> Result<(), SourceExecutionError>,
        observe_port: impl FnMut(PortCycle),
    ) -> Result<TraceOutput<()>, SourceExecutionError> {
        let output = self.try_execute_precompiles_observed(
            program,
            inputs,
            observe_row,
            observe_port,
            false,
        )?;
        Ok(TraceOutput::with_dimensions(
            output.dimensions,
            (),
            output.device,
            output.final_memory,
            output.advice_tape,
        ))
    }

    /// Delivers each port's facts after its row and collects live precompile
    /// records when requested. An error invalidates earlier observations.
    pub fn try_execute_precompiles_observed(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        mut observe_row: impl FnMut(
            usize,
            SourceTraceRow,
            Option<SecondWord>,
        ) -> Result<(), SourceExecutionError>,
        observe_port: impl FnMut(PortCycle),
        capture_records: bool,
    ) -> Result<TraceOutput<ExecutionRecords>, SourceExecutionError> {
        self.try_execute_precompiles_observed_with_pairs(
            program,
            inputs,
            |cycle, row, second, _| observe_row(cycle, row, second),
            observe_port,
            capture_records,
        )
    }

    /// Delivers each GF pair's high words alongside its single source row.
    pub fn try_execute_precompiles_observed_with_pairs(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        mut observe_row: impl FnMut(
            usize,
            SourceTraceRow,
            Option<SecondWord>,
            Option<GfPairWords>,
        ) -> Result<(), SourceExecutionError>,
        mut observe_port: impl FnMut(PortCycle),
        capture_records: bool,
    ) -> Result<TraceOutput<ExecutionRecords>, SourceExecutionError> {
        let mut execution = self.start_execution(program, inputs)?;
        let mut rows = Vec::new();
        let mut second_words = Vec::new();
        let mut calls = CallRecords::new(capture_records);
        loop {
            let first = execution.dimensions.trace_length;
            let more = execution.program.run_steps_inner::<true>(
                &mut execution.cpu,
                &mut execution.dimensions,
                |row, second| {
                    rows.push(row);
                    second_words.extend(second);
                },
                Some(&mut calls),
                Some(1),
                |_| {},
            )?;
            let mut seconds = second_words.drain(..).peekable();
            let mut pairs = calls.gf_pairs.drain(..).peekable();
            for (offset, row) in rows.drain(..).enumerate() {
                let cycle = first + offset;
                let second = seconds.next_if(|word| word.row == cycle as u64);
                let pair = pairs.next_if(|words| words.cycle == cycle as u64);
                observe_row(cycle, row, second, pair)?;
            }
            if seconds.next().is_some() {
                return Err(
                    TraceError::Backend("Keccak observer second word has no source row").into(),
                );
            }
            if pairs.next().is_some() {
                return Err(
                    TraceError::Backend("Keccak observer GF pair has no source row").into(),
                );
            }
            for record in calls.ports.drain(..) {
                observe_port(record);
            }
            if !more {
                break;
            }
        }
        #[cfg(feature = "trace-timing")]
        timing::update(&execution.program.measurements, |m| {
            let count = execution.dimensions.trace_length as u64;
            m.instruction_visits += count;
            m.rows_emitted += count;
            m.source_row_bytes_produced += count * std::mem::size_of::<SourceTraceRow>() as u64;
            m.source_done = Some(Instant::now());
        });
        Ok(execution.into_output(calls.execution.unwrap_or_default()))
    }
}

#[cfg(test)]
#[expect(clippy::assert_is_empty, clippy::unreadable_literal)]
mod tests;
