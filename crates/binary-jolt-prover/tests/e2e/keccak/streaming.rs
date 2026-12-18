use binary_jolt_arith::{
    family::{calls, Call},
    Addon, Configuration, KeccakCall, Mode,
};
use binary_jolt_isa::{DecodeMode, PortCounts, PortCycle, SecondWord};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkingError},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::{
    adapt_with_keccak_records, preprocess_with_configuration, Execution, FactEmissionError,
    IncrementalMemoryCallAdapter, MemoryCallBatch,
};
use binary_jolt_tracer::{KeccakTrace, SourceChunk, SourceChunkSink, SourceTracerBackend};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    join::ExecutionStatement,
    program::{MachineConfig, ProgramMode},
    statement::Statement,
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs};
use rayon::ThreadPoolBuilder;
use std::{convert::Infallible, num::NonZeroUsize, ops::Range};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{
    asm,
    keccak_chunks::Fixture,
    segment_columns::{assert_chunks_match_serial, expand_chunks},
    segment_replay::{assert_recorded_replays, SERIAL},
};

fn address(words: &mut Vec<u32>, register: u8, address: u64) {
    let upper = (address + 0x800) & !0xfff;
    words.extend([
        asm::lui(register, (upper as u32 as i32) >> 12),
        asm::slli(register, register, 32),
        asm::srli(register, register, 32),
        asm::addi(register, register, (address as i64 - upper as i64) as i32),
    ]);
}

// keep: (c) batching the source calls differently leaves every chunk proof unchanged
/// One batch holds both calls, so the adapter lowers them
/// in one parallel pass; the chunks match those of one batch per call.
#[test]
fn one_source_batch_proves_the_chunks_of_call_batches() {
    assert_eq!(
        prove_streamed_keccak(false, 0, true),
        prove_streamed_keccak(false, 0, false)
    );
}

// keep: (c) a link write in the last row survives both partial and exact padding
#[test]
fn link_write_before_halt_survives_streamed_keccak_padding() {
    let (rows, _) = prove_streamed_keccak(true, 0, false);
    let exact_rows = rows.next_power_of_two();
    assert_ne!(rows, exact_rows);
    assert_eq!(
        prove_streamed_keccak(true, exact_rows - rows, false).0,
        exact_rows
    );
}

/// Returns the adapted row count and each chunk's proof bytes.
fn prove_streamed_keccak(
    link_before_halt: bool,
    extra_nops: usize,
    one_batch: bool,
) -> (usize, Vec<Vec<u8>>) {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 16384,
        program_size: Some(0),
    };
    let io = MemoryLayout::try_new(&memory).unwrap();
    let mut words = Vec::new();
    address(&mut words, 20, io.output_start);
    address(&mut words, 10, RAM_START_ADDRESS + 0x2000);
    words.push(asm::addi(11, 10, 512));
    words.resize(60, asm::addi(0, 0, 0));
    words.extend([
        KeccakCall::KeccakF.word(),
        asm::ld(7, 10, 0),
        asm::sd(20, 7, 0),
        asm::addi(8, 0, 0x5a5),
        asm::sd(20, 8, 16),
        asm::addi(10, 10, 256),
        KeccakCall::KeccakFXor.word(),
        asm::ld(7, 10, 0),
        asm::sd(20, 7, 8),
    ]);
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), extra_nops));
    if link_before_halt {
        words.push(asm::jal(1, 4));
    }
    let halt_pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mut program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    program.bytecode = program.bytecode.with_continuations().unwrap();
    let entry_pc = program.entry_pc;
    let memory = program.memory_config;
    let row = rows::fixture(configuration, 2).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        program.entry_pc,
    )
    .unwrap();
    let profile = configuration.source_profile();
    let tracer = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
        .with_misaligned_accesses(true);
    let guest = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory);
    let source = tracer.trace_keccak(&guest, inputs.clone()).unwrap();
    assert_recorded_replays(
        &tracer,
        &guest,
        inputs,
        preprocessing.bytecode(),
        DecodeMode::Strict,
        None,
        &source,
    );
    // Keccak-f[1600](0)'s first lane is the frozen Keccak reference vector.
    let expected = [0xf125_8f79_40e1_dde7u64, 0xf125_8f79_40e1_dde7, 0x5a5]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(source.device.outputs, expected);
    assert!(!source.device.panic);
    let raw = source.trace;
    let link = link_before_halt.then(|| {
        let row = raw.rows.last().unwrap();
        assert_ne!(row.rd_pre_value(), halt_pc);
        assert_eq!(row.rd_post_value(), halt_pc);
        row
    });
    assert_eq!(raw.ports.len(), 2);
    assert_eq!(raw.second_words, [] as [SecondWord; 0]);
    let first_end = raw.ports[0].cycle + 1;
    let second_start = raw.ports[1].cycle;
    let second_end = second_start + 1;
    assert!(first_end < second_start);
    let statement = Statement {
        device: source.device,
        continuation: None,
    };
    let parameters = preprocessing.registered_parameters().unwrap();
    let backend = BinaryJoltBackend::optimized();
    let execution = retained_execution(&preprocessing, &statement, &raw);
    let mut prover = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<6>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_validated_trace_and_ports(
        &execution.facts[..execution.source_rows],
        &execution.ports,
        &[],
    )
    .unwrap()
    .into_prover(&backend);
    let mut witness_builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<6>(),
        None,
        &parameters,
    )
    .unwrap();
    let mut chunks = Vec::new();
    let mut certificates = Vec::new();
    let mut emitted_rows = 0;
    let mut cut_rows = 0;
    let image = preprocessing.image();
    let mut adapter = IncrementalMemoryCallAdapter::new(
        preprocessing.bytecode(),
        &image,
        statement.device.memory_layout.clone(),
        entry_pc,
        |batch: MemoryCallBatch<'_>| -> Result<(), FactEmissionError<ChunkingError>> {
            witness_builder
                .queue_port_calls(batch.ports)
                .map_err(FactEmissionError::Destination)?;
            prover
                .queue_port_calls(batch.ports)
                .map_err(FactEmissionError::Destination)?;
            let mut facts = batch.facts;
            while !facts.is_empty() {
                let (chunk, rest) = witness_builder
                    .extend(facts)
                    .map_err(FactEmissionError::Destination)?;
                drop(chunk);
                facts = rest;
            }
            for &fact in batch.facts {
                emitted_rows += 1;
                if let Some(proven) = prover.push(fact).map_err(FactEmissionError::Destination)? {
                    cut_rows += proven
                        .chunk
                        .statement
                        .continuation
                        .as_ref()
                        .unwrap()
                        .t_c()
                        .unwrap() as usize;
                    if let Some(certificate) = proven.certificate {
                        certificates.push(certificate);
                    }
                    chunks.push(proven.chunk);
                }
            }
            Ok(())
        },
    )
    .unwrap();
    let mut start = 0;
    let mut batch_calls = Vec::new();
    let ends = if one_batch {
        vec![raw.rows.len()]
    } else {
        vec![first_end, second_start, second_end, raw.rows.len()]
    };
    for end in ends {
        let batch = SourceChunk {
            ordinal: batch_calls.len(),
            first_cycle: start,
            rows: raw.rows[start..end].to_vec(),
            second_words: Vec::new(),
            gf_pairs: Vec::new(),
        };
        let mut ports: Vec<_> = raw
            .ports
            .iter()
            .filter(|call| (start..end).contains(&call.cycle))
            .cloned()
            .collect();
        assert!(batch.rows.len() <= 128 || one_batch);
        batch_calls.push(ports.len());
        adapter.push_with_ports(&batch, &mut ports).unwrap();
        start = end;
    }
    let (summary, stall) = adapter.finish().unwrap();
    assert_eq!(summary.source_rows, raw.rows.len());
    assert_eq!(summary.source_rows, emitted_rows);
    let final_rows = summary.source_rows - cut_rows;
    let capacity = 1 << 6;
    assert!((1..=capacity).contains(&final_rows));
    if one_batch {
        assert_eq!(batch_calls, [2]);
    } else {
        assert_eq!(batch_calls, [1, 0, 1, 0]);
    }
    let final_chunk = witness_builder.finish_with_stall(stall).unwrap();
    if let Some(link) = link {
        assert_eq!(final_chunk.witness.final_registers()[1], halt_pc);
        assert_eq!(
            final_chunk
                .witness
                .cycle_words(final_rows - 1)
                .unwrap()
                .rd_pre_value,
            link.rd_pre_value()
        );
        if final_rows < capacity {
            assert_eq!(
                final_chunk.witness.cycle_words(final_rows).unwrap().next_pc,
                halt_pc
            );
        }
    }
    drop(final_chunk);
    let proven = prover.finish_with_stall(stall).unwrap();
    if let Some(certificate) = proven.certificate {
        certificates.push(certificate);
    }
    chunks.push(proven.chunk);
    assert!((2..=8).contains(&chunks.len()));
    assert_eq!(certificates.len(), chunks.len() - 1);
    compose(
        FlatDecoded::new(
            preprocessing.verifier(),
            &ExecutionStatement {
                statement,
                n_max: 8,
            },
            &chunks,
            &certificates,
        ),
        NoObserver,
    )
    .unwrap();
    (
        summary.source_rows,
        chunks.into_iter().map(|chunk| chunk.proof).collect(),
    )
}

fn retained_execution(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    trace: &KeccakTrace,
) -> Execution {
    adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &statement.device.memory_layout,
        preprocessing.program().metadata().entry_pc,
        KeccakTrace {
            rows: trace.rows.clone(),
            ports: trace.ports.clone(),
            records: trace.records.clone(),
            ..KeccakTrace::default()
        },
    )
    .unwrap()
}

/// Nominal source batch width for serial and parallel port replay.
const SOURCE_BATCH: usize = 16;

/// Encodes an RV64M instruction; `wide` selects the 32-bit OP-32 forms.
fn m(funct3: u32, wide: bool, rd: u8, rs1: u8, rs2: u8) -> u32 {
    let opcode = if wide { 0x3b } else { 0x33 };
    opcode
        | u32::from(rd) << 7
        | funct3 << 12
        | u32::from(rs1) << 15
        | u32::from(rs2) << 20
        | 1 << 25
}

/// Every RV64M instruction on x7 and x8, then an unsigned divide by zero.
fn m_block(words: &mut Vec<u32>) {
    let forms = [
        (0, false),
        (1, false),
        (2, false),
        (3, false),
        (4, false),
        (5, false),
        (6, false),
        (7, false),
        (0, true),
        (4, true),
        (5, true),
        (6, true),
        (7, true),
    ];
    for ((funct3, wide), rd) in forms
        .into_iter()
        .zip([13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26])
    {
        words.push(m(funct3, wide, rd, 7, 8));
    }
    words.push(m(5, false, 27, 7, 0));
}

/// A source batch's cycles and the cycles of each of its Keccak calls.
struct Shape {
    cycles: Range<usize>,
    calls: Vec<Range<usize>>,
}

/// Passes each source batch to the adapter and records its shape.
struct Batches<'a, F> {
    adapter: IncrementalMemoryCallAdapter<'a, F, ChunkingError>,
    shapes: Vec<Shape>,
}

impl<F> SourceChunkSink for Batches<'_, F>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<ChunkingError>>,
{
    type Output = Self;
    type Error = Infallible;
    fn push(&mut self, chunk: SourceChunk) -> Result<(), Infallible> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        mut ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Infallible> {
        let calls = ports
            .iter()
            .map(|call| call.cycle..call.cycle + 1)
            .collect();
        self.shapes.push(Shape {
            cycles: chunk.first_cycle..chunk.first_cycle + chunk.rows.len(),
            calls,
        });
        self.adapter.push_with_ports(&chunk, &mut ports).unwrap();
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self, Infallible> {
        Ok(self)
    }
}

// keep: (c) fused and streamed witnesses match the serial interpreter for mixed M and Keccak
#[test]
fn parallel_extend_matches_serial_push_on_mixed_keccak_and_m_work() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 131_072,
        program_size: Some(0),
    };
    let io = MemoryLayout::try_new(&memory).unwrap();
    let mut words = Vec::new();
    address(&mut words, 20, io.output_start);
    address(&mut words, 10, RAM_START_ADDRESS + 0x10000);
    words.extend([
        asm::addi(11, 10, 512),
        asm::addi(7, 0, -1234),
        asm::addi(8, 0, 37),
    ]);
    words.push(m(0, true, 13, 7, 8));
    words.push(KeccakCall::KeccakF.word());
    words.push(asm::ld(7, 10, 0));
    words.push(m(0, true, 13, 7, 8));
    words.push(asm::sd(20, 13, 0));
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 2048));
    m_block(&mut words);
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 2048));
    words.push(asm::addi(10, 10, 256));
    words.push(KeccakCall::KeccakFXor.word());
    words.extend([asm::ld(7, 10, 0), asm::sd(20, 7, 8)]);
    words.push(m(0, true, 13, 7, 8));
    words.push(asm::sd(20, 15, 16));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mut program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    program.bytecode = program.bytecode.with_continuations().unwrap();
    let entry_pc = program.entry_pc;
    let memory = program.memory_config;
    let row = rows::fixture(configuration, 2).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        program.entry_pc,
    )
    .unwrap();
    let profile = configuration.source_profile();
    let tracer = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
        .with_misaligned_accesses(true);
    let source = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory);
    let batch = NonZeroUsize::new(SOURCE_BATCH).unwrap();
    let retained = SERIAL
        .install(|| tracer.trace_keccak(&source, inputs.clone()))
        .unwrap();
    assert_recorded_replays(
        &tracer,
        &source,
        inputs.clone(),
        preprocessing.bytecode(),
        DecodeMode::Strict,
        None,
        &retained,
    );
    assert!(!retained.device.panic);
    assert_eq!(retained.trace.second_words, [] as [SecondWord; 0]);
    let statement = Statement {
        device: retained.device,
        continuation: None,
    };
    let execution = retained_execution(&preprocessing, &statement, &retained.trace);
    let parameters = preprocessing.registered_parameters().unwrap();
    let backend = BinaryJoltBackend::optimized();
    let image = preprocessing.image();
    let facts = &execution.facts[..execution.source_rows];
    let builder = || {
        ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<11>(),
            None,
            &parameters,
        )
        .unwrap()
    };
    let supplied = || {
        builder()
            .with_validated_trace_and_ports(facts, &execution.ports, &[])
            .unwrap()
            .with_supplied_records(execution.precompile_records.clone().unwrap())
    };
    let mut serial = supplied().admitting();
    serial.queue_port_calls(&execution.ports).unwrap();
    let serial = serial.collect_chunks(facts).unwrap();
    let fused = expand_chunks(
        builder().admitting(),
        &tracer,
        &source,
        inputs.clone(),
        |scout| assert_eq!(scout.device(), &statement.device),
    );

    let (mut streaming, mut parallel_sealer) = supplied().into_prover(&backend).into_parts();
    let mut parallel = Vec::new();
    let mut parallel_facts = Vec::new();
    let adapter = IncrementalMemoryCallAdapter::new(
        preprocessing.bytecode(),
        &image,
        statement.device.memory_layout.clone(),
        entry_pc,
        |batch: MemoryCallBatch<'_>| -> Result<(), FactEmissionError<ChunkingError>> {
            streaming
                .queue_ports(batch.ports, batch.straddles)
                .map_err(FactEmissionError::Destination)?;
            parallel_facts.extend_from_slice(batch.facts);
            let mut rest = batch.facts;
            while !rest.is_empty() {
                let (chunk, tail) = streaming
                    .extend(rest)
                    .map_err(FactEmissionError::Destination)?;
                parallel.extend(chunk);
                rest = tail;
            }
            Ok(())
        },
    )
    .unwrap();
    let sink = Batches {
        adapter,
        shapes: Vec::new(),
    };
    let output = ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            tracer
                .with_replay_chunk_rows(batch)
                .trace_into(&source, inputs, sink)
        })
        .unwrap();
    assert_eq!(output.device, statement.device);
    let Batches { adapter, shapes } = output.trace;
    let (summary, stall) = adapter.finish().unwrap();
    assert_eq!(summary.source_rows, facts.len());
    parallel.push(streaming.finish_with_stall(stall).unwrap());
    assert_eq!(parallel_facts, facts);
    for actual in [&fused, &parallel] {
        assert_chunks_match_serial(actual, &serial.chunks);
        assert!(actual
            .iter()
            .filter_map(|chunk| chunk.snapshot_out.as_ref())
            .map(|snapshot| (snapshot.identity(), snapshot.rows()))
            .eq(serial
                .snapshots
                .iter()
                .map(|snapshot| (snapshot.identity(), snapshot.rows()))));
    }

    let calls_in_batches: Vec<_> = shapes
        .iter()
        .flat_map(|shape| {
            shape.calls.iter().inspect(|call| {
                assert!(shape.cycles.contains(&call.start) && call.end <= shape.cycles.end);
            })
        })
        .collect();
    assert_eq!(calls_in_batches.len(), 2);
    let first_call = shapes
        .iter()
        .position(|shape| !shape.calls.is_empty())
        .unwrap();
    assert!(shapes[first_call + 1..]
        .iter()
        .any(|shape| shape.calls.is_empty()));

    // M work in the execution, and one non-final chunk with M work and no
    // Keccak call; the final chunk is partial.
    let rows = preprocessing.bytecode().rows();
    let is_m = |call: &Call| matches!(call.mode, Mode::Mul(_));
    let modes = calls(rows, facts).unwrap();
    assert!(modes
        .iter()
        .any(|call| matches!(call.mode, Mode::Mul(opcode) if opcode.direct())));
    assert!(modes
        .iter()
        .any(|call| matches!(call.mode, Mode::Mul(opcode) if !opcode.direct())));
    let mut start = 0;
    let mut m_only = 0;
    for chunk in &serial.chunks[..serial.chunks.len() - 1] {
        let end = start
            + chunk
                .statement
                .continuation
                .as_ref()
                .unwrap()
                .t_c()
                .unwrap() as usize;
        if facts[start..end]
            .iter()
            .all(|fact| rows[fact.bytecode_index as usize].call.is_none())
            && calls(rows, &facts[start..end]).unwrap().iter().any(is_m)
        {
            m_only += 1;
        }
        start = end;
    }
    assert!(m_only >= 1);
    assert!((1..1 << 11).contains(&(facts.len() - start)));

    assert!(fused.len() <= 8);
    let (_, mut fused_sealer) = builder().into_prover(&backend).into_parts();
    let mut chunks = Vec::new();
    let mut certificates = Vec::new();
    for (expected, chunk) in parallel.into_iter().zip(fused) {
        let expected = parallel_sealer.prove(expected).unwrap();
        let proven = fused_sealer.prove(chunk).unwrap();
        assert_eq!(proven.chunk.statement, expected.chunk.statement);
        assert_eq!(proven.chunk.proof, expected.chunk.proof);
        assert_eq!(proven.certificate, expected.certificate);
        certificates.extend(proven.certificate);
        chunks.push(proven.chunk);
    }
    compose(
        FlatDecoded::new(
            preprocessing.verifier(),
            &ExecutionStatement {
                statement: statement.clone(),
                n_max: 8,
            },
            &chunks,
            &certificates,
        ),
        NoObserver,
    )
    .unwrap();
}

// keep: (e) a port record queued after its cycle was emitted poisons the builder
#[test]
fn a_record_arriving_after_its_first_fact_invalidates_the_builder() {
    let fixture = Fixture::literal(63, KeccakCall::KeccakF);
    let parameters = fixture.preprocessing.registered_parameters().unwrap();
    let (mut cut, _) = ChunkBuilder::new(
        &fixture.preprocessing,
        &fixture.statement,
        fixture.log_t,
        None,
        &parameters,
    )
    .unwrap()
    .into_stages();
    let record = fixture.ports.first().unwrap();
    let (completed, remaining) = cut.extend(&fixture.facts[..=record.cycle]).unwrap();
    assert!(completed.is_none() && remaining.is_empty());
    assert!(matches!(
        cut.queue_port_calls(std::slice::from_ref(record)),
        Err(ChunkingError::Dimension)
    ));
    assert!(matches!(
        cut.extend(&fixture.facts[record.cycle + 1..]),
        Err(ChunkingError::Dimension)
    ));
}
