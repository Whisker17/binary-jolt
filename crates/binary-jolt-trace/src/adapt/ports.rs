use std::{error::Error, ops::Range};

use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{straddle::StraddleCycle, Bytecode, CycleFacts, Variant, WORD_BYTES};
use binary_jolt_isa::{PortCall, PortCounts, PortCycle, PortFixture, PortWords, SourceTraceRow};
use binary_jolt_tracer::{
    KeccakTrace, SourceChunk, SourceChunkSink, SourceSinkError, SourceTracerBackend,
};
use common::jolt_device::MemoryLayout;
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs, TraceOutput};
use jolt_riscv::RamAccess;

use super::slow::fused;
use super::{
    seal,
    slow::{validate_second_words, CallRows},
    stall, Execution, ExecutionSummary, FactEmissionError, IncrementalError, SlowAdapter,
    TraceSizing,
};
use crate::AdapterError;

/// Adapts the source rows and rebases each port to its adapted cycle.
pub fn adapt_with_keccak_records(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    memory_layout: &MemoryLayout,
    entry_pc: u64,
    trace: KeccakTrace,
) -> Result<Execution, AdapterError> {
    let _ = TraceSizing::Single.padded_len(trace.rows.len())?;
    let mut state = SlowAdapter::new(
        bytecode,
        image,
        memory_layout.clone(),
        entry_pc,
        TraceSizing::Single,
    )?;
    let KeccakTrace {
        rows,
        second_words,
        mut ports,
        gf_pairs,
        records,
    } = trace;
    let chunk = SourceChunk {
        ordinal: 0,
        first_cycle: 0,
        rows,
        second_words,
        gf_pairs,
    };
    state.push_ports(&chunk, &mut ports)?;
    let mut straddles = Vec::new();
    state.append_straddles(&chunk, &mut straddles)?;
    state.adapter.gf_pairs = chunk.gf_pairs;
    let mut execution = state.finish()?;
    execution.precompile_records = records;
    execution.ports = ports;
    execution.straddles = straddles;
    Ok(execution)
}

/// Adapts a Zicclsm trace without port calls: each straddle is one fact and
/// one [`StraddleCycle`] at that cycle.
pub(crate) fn trace_fused(
    backend: &SourceTracerBackend,
    program: &JoltProgram,
    inputs: TraceInputs,
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    memory_layout: MemoryLayout,
    entry_pc: u64,
) -> Result<TraceOutput<Execution>, AdapterError> {
    let state = SlowAdapter::new(
        bytecode,
        image,
        memory_layout,
        entry_pc,
        TraceSizing::Single,
    )?;
    let mut straddles = Vec::new();
    let mut sink = CollectFacts::new(state);
    sink.straddles = Some(&mut straddles);
    let output = backend
        .trace_into(program, inputs, sink)
        .map_err(adapt_sink_error)?;
    let (mut execution, _) = output.trace;
    execution.straddles = straddles;
    Ok(TraceOutput::with_dimensions(
        output.dimensions,
        execution,
        output.device,
        output.final_memory,
        output.advice_tape,
    ))
}

impl Execution {
    /// Adapts fixture rows and retains ports and straddles at adapted cycle ordinals.
    #[expect(clippy::type_complexity, reason = "the port trace's three outputs")]
    pub fn trace_ports_with_straddles(
        backend: &SourceTracerBackend,
        program: &JoltProgram,
        inputs: TraceInputs,
        fixture: PortFixture,
        bytecode: &Bytecode,
        image: &[(u64, u64)],
        entry_pc: u64,
    ) -> Result<TraceOutput<(Self, Vec<PortCycle>, Vec<StraddleCycle>)>, AdapterError> {
        let memory_layout = MemoryLayout::try_new(&inputs.memory_config)?;
        let state = SlowAdapter::new(
            bytecode,
            image,
            memory_layout,
            entry_pc,
            TraceSizing::Single,
        )?;
        let mut straddles = Vec::new();
        let mut sink = CollectFacts::new(state);
        sink.straddles = Some(&mut straddles);
        let output = backend
            .trace_ports_into(program, inputs, fixture, sink)
            .map_err(adapt_sink_error)?;
        let (execution, ports) = output.trace;
        Ok(TraceOutput::with_dimensions(
            output.dimensions,
            (execution, ports, straddles),
            output.device,
            output.final_memory,
            output.advice_tape,
        ))
    }
}

fn adapt_sink_error(error: SourceSinkError<AdapterError>) -> AdapterError {
    match error {
        SourceSinkError::Trace(error) => AdapterError::Trace(error),
        SourceSinkError::Sink(error) => error,
    }
}

struct CollectFacts<'a> {
    state: SlowAdapter<'a>,
    ports: Vec<PortCycle>,
    records: Option<ExecutionRecords>,
    error: Option<AdapterError>,
    straddles: Option<&'a mut Vec<StraddleCycle>>,
}

impl<'a> CollectFacts<'a> {
    fn new(state: SlowAdapter<'a>) -> Self {
        Self {
            state,
            ports: Vec::new(),
            records: None,
            error: None,
            straddles: None,
        }
    }
}

impl SourceChunkSink for CollectFacts<'_> {
    type Output = (Execution, Vec<PortCycle>);
    type Error = AdapterError;

    const RECORD_PRECOMPILES: bool = true;

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), AdapterError> {
        self.records
            .get_or_insert_with(ExecutionRecords::default)
            .append(records);
        let (ports, counts) = ports.unwrap_or_default();
        self.push_with_ports(chunk, ports, counts)
    }

    fn push(&mut self, chunk: SourceChunk) -> Result<(), AdapterError> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        mut ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), AdapterError> {
        if self.error.is_some() {
            return Ok(());
        }
        let pushed = self.state.push_ports(&chunk, &mut ports);
        let pushed = pushed.and_then(|()| match &mut self.straddles {
            Some(out) => self.state.append_straddles(&chunk, out),
            None => Ok(()),
        });
        if let Err(error) = pushed {
            return match error {
                AdapterError::Allocation { .. }
                | AdapterError::TraceTooLarge { .. }
                | AdapterError::TraceExponentTooLarge { .. } => Err(error),
                _ => {
                    self.state.adapter.facts = Vec::new();
                    self.ports = Vec::new();
                    self.error = Some(error);
                    Ok(())
                }
            };
        }
        self.ports
            .try_reserve(ports.len())
            .map_err(|_| AdapterError::Allocation {
                facts: self.ports.len() + ports.len(),
            })?;
        self.ports.append(&mut ports);
        self.state.adapter.gf_pairs.extend(chunk.gf_pairs);
        Ok(())
    }

    fn finish(mut self, _: ExecutionDimensions) -> Result<Self::Output, AdapterError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        self.state.adapter.precompile_records = self.records;
        Ok((self.state.finish()?, self.ports))
    }
}

impl SlowAdapter<'_> {
    fn append_straddles(
        &self,
        chunk: &SourceChunk,
        out: &mut Vec<StraddleCycle>,
    ) -> Result<(), AdapterError> {
        // A collecting adapter appends in place. A streaming adapter clears
        // its buffer after each delivery. Both end with this chunk's facts.
        let first = self.adapter.facts.len() - chunk.rows.len();
        let start = out.len();
        fused::events(
            self.adapter.pass.bytecode,
            chunk.first_cycle,
            &self.adapter.facts[first..],
            &chunk.rows,
            &chunk.second_words,
            out,
        )?;
        let first_adapted = self.adapter.rows - chunk.rows.len();
        for straddle in &mut out[start..] {
            straddle.cycle = first_adapted + (straddle.cycle - chunk.first_cycle);
        }
        Ok(())
    }

    fn push_ports(
        &mut self,
        chunk: &SourceChunk,
        ports: &mut [PortCycle],
    ) -> Result<(), AdapterError> {
        let expected = self.source_rows;
        if chunk.first_cycle != expected {
            return Err(AdapterError::SourceChunkOrder {
                expected,
                actual: chunk.first_cycle,
            });
        }
        if !self.adapter.pass.bytecode.configuration().port_calls() && ports.is_empty() {
            if chunk.rows.is_empty() {
                return validate_second_words(expected..expected, &chunk.second_words);
            }
            self.convert(&chunk.rows, &chunk.second_words)?;
            return self
                .adapter
                .error
                .take()
                .map_or(Ok(()), |(_, error)| Err(error));
        }
        let mut previous = None;
        for port in ports.iter() {
            if previous.is_some_and(|cycle| cycle >= port.cycle)
                || port
                    .cycle
                    .checked_sub(expected)
                    .is_none_or(|local| local >= chunk.rows.len())
            {
                return Err(port_error(port));
            }
            previous = Some(port.cycle);
        }
        let start = self.adapter.rows;
        self.convert_with_calls(&chunk.rows, &chunk.second_words, Some(ports))?;
        let adapter = &mut self.adapter;
        if let Some((_, error)) = adapter.error.take() {
            return Err(error);
        }
        for port in ports {
            let local = port.cycle - expected;
            for words in &port.ports {
                let last = port_last_address(words).ok_or_else(|| port_error(port))?;
                adapter.max_index = adapter
                    .max_index
                    .max(adapter.memory_layout.remapped_word_address(last)?);
            }
            port.cycle = start + local;
        }
        Ok(())
    }
}

fn port_error(port: &PortCycle) -> AdapterError {
    let cycle = port.cycle;
    match port.call {
        PortCall::Keccak(_) => AdapterError::KeccakCall { cycle },
        PortCall::Bigint(_) => AdapterError::BigintCall { cycle },
    }
}

impl CallRows for PortCycle {
    fn window(&self) -> Range<usize> {
        self.cycle..self.cycle.saturating_add(1)
    }

    fn check_row(
        &self,
        bytecode: &Bytecode,
        rows: &[SourceTraceRow],
        source_start: usize,
        cycle: usize,
    ) -> Result<(), AdapterError> {
        let error = || port_error(self);
        let source = cycle
            .checked_sub(source_start)
            .and_then(|local| rows.get(local))
            .ok_or_else(error)?;
        let index = bytecode.index_of_pc(source.pc()).ok_or_else(error)?;
        let row = bytecode.rows().get(index).ok_or_else(error)?;
        if row.variant != Some(Variant::ADVICE)
            || row.call.is_none()
            || row.imm != u64::from(self.call.advice_code())
            || source.next_pc() != row.fall_through_pc
            || source.ram_access() != RamAccess::NoOp
            || source.rd_pre_value() != source.rd_post_value()
        {
            return Err(error());
        }
        let mut recorded = self.ports.iter();
        for descriptor in self.call.ports() {
            let port = recorded.next().ok_or_else(error)?;
            let base = source
                .register_value(descriptor.base_register)
                .ok_or_else(error)?;
            let offset = u64::try_from(descriptor.ram_first_word)
                .ok()
                .and_then(|offset| offset.checked_mul(WORD_BYTES))
                .ok_or_else(error)?;
            if base.checked_add(offset) != Some(port.first_address)
                || !port.first_address.is_multiple_of(WORD_BYTES)
                || port.pre_words.len() != descriptor.words
                || port.xor_deltas.as_ref().map(Vec::len)
                    != descriptor.access.writes().then_some(descriptor.words)
            {
                return Err(error());
            }
        }
        if recorded.next().is_some() {
            return Err(error());
        }
        Ok(())
    }
}

pub(super) fn port_last_address(port: &PortWords) -> Option<u64> {
    let last_lane = (port.pre_words.len() as u64).checked_sub(1)?;
    port.first_address
        .checked_add(last_lane.checked_mul(WORD_BYTES)?)
}

/// Enqueue the ports before consuming the facts, which may seal the preceding chunk.
pub struct MemoryCallBatch<'a> {
    pub facts: &'a [CycleFacts],
    pub ports: &'a [PortCycle],
    pub straddles: &'a [StraddleCycle],
}

/// Lowers the next source interval and its port calls into one batch.
///
/// Consumer semantic errors defer to finish and suppress later emission;
/// destination errors stop delivery immediately. An immediate error invalidates
/// all prior output and the caller must stop using this adapter. Successful
/// output remains provisional until finish succeeds. The caller must establish
/// source execution completion separately.
pub struct IncrementalMemoryCallAdapter<'a, F, E> {
    state: SlowAdapter<'a>,
    last: Option<CycleFacts>,
    error: Option<IncrementalError<E>>,
    straddles: Vec<StraddleCycle>,
    emit: F,
}

impl<'a, F, E> IncrementalMemoryCallAdapter<'a, F, E>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<E>>,
{
    pub fn new(
        bytecode: &'a Bytecode,
        image: &'a [(u64, u64)],
        memory_layout: MemoryLayout,
        entry_pc: u64,
        emit: F,
    ) -> Result<Self, AdapterError> {
        Ok(Self {
            state: SlowAdapter::new(
                bytecode,
                image,
                memory_layout,
                entry_pc,
                TraceSizing::Streaming,
            )?,
            last: None,
            error: None,
            straddles: Vec::new(),
            emit,
        })
    }

    pub fn push(&mut self, chunk: &SourceChunk) -> Result<(), IncrementalError<E>> {
        self.push_with_ports(chunk, &mut [])
    }

    /// Delivers one fixture batch after adjusting the port cycles for source expansion.
    pub fn push_with_ports(
        &mut self,
        chunk: &SourceChunk,
        ports: &mut [PortCycle],
    ) -> Result<(), IncrementalError<E>> {
        if self.error.is_some() {
            return Ok(());
        }
        self.state.push_ports(chunk, ports)?;
        self.state.append_straddles(chunk, &mut self.straddles)?;
        self.last = self.state.adapter.facts.last().copied();
        let result = (self.emit)(MemoryCallBatch {
            facts: &self.state.adapter.facts,
            ports,
            straddles: &self.straddles,
        });
        self.state.adapter.facts.clear();
        self.straddles.clear();
        match result {
            Ok(()) => Ok(()),
            Err(FactEmissionError::Semantic(error)) => {
                self.error = Some(IncrementalError::Consumer(error));
                Ok(())
            }
            Err(FactEmissionError::Destination(error)) => Err(IncrementalError::Consumer(error)),
        }
    }

    /// Returns whole-execution geometry and a separate canonical padding fact.
    /// Seal checks the stall and fixed point when whole-execution padding is
    /// required. A power-of-two row count skips the fixed-point check, but still
    /// returns the stall because text-boundary cuts can leave a partial chunk.
    /// The consumer checks any final-chunk padding and must establish source
    /// execution completion separately. Padding facts are never emitted.
    pub fn finish(mut self) -> Result<(ExecutionSummary, CycleFacts), IncrementalError<E>> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        if let Some((_, error)) = self.state.adapter.error.take() {
            return Err(error.into());
        }
        let adapter = &self.state.adapter;
        let (summary, stall_cycle) = seal(
            &adapter.pass,
            adapter.image,
            &adapter.memory_layout,
            adapter.rows,
            adapter.max_index,
            self.last,
            TraceSizing::Streaming,
        )?;
        let stall_cycle = match stall_cycle {
            Some(fact) => fact,
            None => stall(adapter.pass.bytecode, adapter.rows, summary.final_pc)?,
        };
        Ok((summary, stall_cycle))
    }
}

impl<F, E> SourceChunkSink for IncrementalMemoryCallAdapter<'_, F, E>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<E>>,
    E: Error + Send + Sync + 'static,
{
    type Output = (ExecutionSummary, CycleFacts);
    type Error = IncrementalError<E>;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        IncrementalMemoryCallAdapter::push(self, &chunk)
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        mut ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Self::Error> {
        IncrementalMemoryCallAdapter::push_with_ports(self, &chunk, &mut ports)
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self::Output, Self::Error> {
        self.finish()
    }
}
