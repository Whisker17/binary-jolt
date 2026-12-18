use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{admit_advice_elf, DecodeMode, PortCounts, PortCycle};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_trace::{
    trace_source_into, Execution, FactEmissionError, IncrementalMemoryCallAdapter, MemoryCallBatch,
};
use binary_jolt_tracer::{KeccakTrace, SourceChunk, SourceChunkSink, SourceTracerBackend};
use binary_jolt_verifier::whir::WhirBits;
use common::jolt_device::MemoryLayout;
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs, TraceOutput};
use std::{convert::Infallible, num::NonZeroUsize};

use crate::segment_replay::assert_recorded_replays;

#[derive(Default)]
struct SourceChunks {
    chunks: Vec<(SourceChunk, Vec<PortCycle>)>,
    records: ExecutionRecords,
}

impl SourceChunkSink for SourceChunks {
    type Output = Self;
    type Error = Infallible;

    const RECORD_PRECOMPILES: bool = true;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Infallible> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Infallible> {
        self.chunks.push((chunk, ports));
        Ok(())
    }

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), Infallible> {
        self.records.append(records);
        let ports = ports.map(|(ports, _)| ports).unwrap_or_default();
        self.chunks.push((chunk, ports));
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self::Output, Infallible> {
        Ok(self)
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "fixture tracing and adaptation must succeed"
)]
pub(super) fn trace_advised_source(
    elf: Vec<u8>,
    inputs: TraceInputs,
    preprocessing: &ProverPreprocessing<WhirBits>,
    entry_pc: u64,
    streaming_rows: NonZeroUsize,
) -> TraceOutput<Execution> {
    let bytecode = preprocessing.bytecode();
    let decode = DecodeMode::Strict;
    let memory = MemoryLayout::try_new(&inputs.memory_config).unwrap();
    let mut backend = SourceTracerBackend::for_bytecode(bytecode, decode)
        .with_program_end_limit(memory.stack_end);
    let protected = if inputs.untrusted_advice.is_empty() {
        None
    } else {
        Some(admit_advice_elf(&elf, &memory, bytecode.pc_base(), bytecode.extent()).unwrap())
    };
    if let Some(protected) = &protected {
        backend = backend.with_protected_words(protected.clone());
    }
    let program = JoltProgram::from_elf_bytes_with_profile(
        elf.clone(),
        bytecode.configuration().source_profile().base_isa(),
    );
    let source = trace_source_into(
        elf,
        inputs.clone(),
        decode,
        bytecode,
        streaming_rows,
        SourceChunks::default(),
    )
    .unwrap();
    let mut facts = Vec::new();
    let mut ports = Vec::new();
    let image = preprocessing.image();
    let mut adapter = IncrementalMemoryCallAdapter::new(
        preprocessing.bytecode(),
        &image,
        source.device.memory_layout.clone(),
        entry_pc,
        |batch: MemoryCallBatch<'_>| -> Result<(), FactEmissionError<Infallible>> {
            facts.extend_from_slice(batch.facts);
            ports.extend_from_slice(batch.ports);
            Ok(())
        },
    )
    .unwrap();
    let SourceChunks { chunks, records } = source.trace;
    let mut trace = KeccakTrace {
        records: Some(records),
        ..KeccakTrace::default()
    };
    for (chunk, mut calls) in chunks {
        // The adapter translates the port cycles into the expanded row indices.
        trace.ports.extend(calls.iter().cloned());
        adapter.push_with_ports(&chunk, &mut calls).unwrap();
        trace.rows.extend(chunk.rows);
        trace.second_words.extend(chunk.second_words);
    }
    let serial = TraceOutput::with_dimensions(
        source.dimensions,
        trace,
        source.device,
        source.final_memory,
        source.advice_tape,
    );
    assert_recorded_replays(
        &backend, &program, inputs, bytecode, decode, protected, &serial,
    );
    let (summary, _) = adapter.finish().unwrap();
    let execution = Execution {
        facts,
        source_rows: summary.source_rows,
        log_K_ram: summary.log_K_ram,
        unaligned_accesses: 0,
        slow_path_cycles: 0,
        precompile_records: None,
        ports,
        gf_pairs: Vec::new(),
        straddles: Vec::new(),
    };
    TraceOutput::with_dimensions(
        serial.dimensions,
        execution,
        serial.device,
        serial.final_memory,
        serial.advice_tape,
    )
}
