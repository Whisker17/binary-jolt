//! The chunk builder and sealer as incremental state machines.
use std::num::NonZeroUsize;

use binary_jolt_prover::continuation::CertificateWorker;
use binary_jolt_trace::{preprocess, FactEmissionError, IncrementalAdapter};

use super::*;

impl Execution {
    fn builder(
        &self,
        log_t: TraceExponent,
        sizes: Option<&'static [u8]>,
    ) -> ChunkBuilder<'_, WhirBits> {
        builder(&self.preprocessing, &self.statement, log_t, sizes).unwrap()
    }
}

/// Pushes facts that must not complete a chunk.
fn buffer(builder: &mut ChunkBuilder<'_, WhirBits>, facts: &[CycleFacts]) {
    for &fact in facts {
        assert!(builder.push(fact).unwrap().is_none());
    }
}

// keep: (a) the builder emits a chunk only once a successor fact proves it nonterminal
#[test]
fn builder_defers_full_chunks_and_rejects_incomplete_executions() {
    let e = execution(
        Configuration::RV64I.with(Addon::Xgf128),
        ProgramMode::Public,
    );
    let mut builder = e.builder(LOG_12, None);
    buffer(&mut builder, &e.facts);
    let single = builder.finish().unwrap();
    assert!(single.statement.continuation.is_none());
    // Xgf128 requires a PAD row only when a second chunk exists.
    let mut builder = e.builder(LOG_10, None);
    buffer(&mut builder, &e.facts[..1024]);
    assert!(matches!(
        builder.push(e.facts[1024]),
        Err(ChunkingError::UnsupportedExecution)
    ));
    assert!(matches!(builder.finish(), Err(ChunkingError::Dimension)));

    let mut e = execution(Configuration::RV64I.with(Addon::Zbc), ProgramMode::Public);
    let mut builder = e.builder(LOG_10, None);
    buffer(&mut builder, &e.facts[..1024]);
    let chunk = builder.push(e.facts[1024]).unwrap().unwrap();
    assert!(matches!(
        chunk.statement.continuation,
        Some(Continuation::First { t_c: 1024, .. })
    ));
    assert!(chunk.snapshot_out.is_some());
    drop(chunk);
    for builder in [builder, e.builder(LOG_10, None)] {
        assert!(matches!(builder.finish(), Err(ChunkingError::Stall)));
    }
    let mut builder = e.builder(LOG_12, Some(&[]));
    buffer(&mut builder, &e.facts);
    assert!(matches!(builder.finish(), Err(ChunkingError::Dimension)));

    let mut builder = e.builder(LOG_10, Some(&[5]));
    buffer(&mut builder, &e.facts[..1024]);
    assert!(matches!(
        builder.push(e.facts[1024]),
        Err(ChunkingError::RamSize { .. })
    ));
    assert!(matches!(
        builder.push(e.facts[1025]),
        Err(ChunkingError::Dimension)
    ));
    assert!(matches!(builder.finish(), Err(ChunkingError::Dimension)));

    e.facts.last_mut().unwrap().next_pc = 1;
    assert!(matches!(
        cut(&e.preprocessing, &e.statement, LOG_12, &e.facts, None),
        Err(ChunkingError::Prover(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::FinalPcMisaligned { final_pc: 1 }
        )))
    ));
}

// keep: (a) the sealer takes chunks in order and closes after an error or the terminal chunk
#[test]
fn split_sealer_proves_buffered_witnesses_and_closes_on_error_or_terminal() {
    let e = rv64i(ProgramMode::Public);
    let prepare = || {
        let builder = e.builder(TraceExponent::literal::<11>(), None);
        let (mut builder, sealer) = builder.into_prover(backend()).into_parts();
        let mut witnesses = Vec::new();
        for &fact in &e.facts {
            witnesses.extend(builder.push(fact).unwrap());
        }
        witnesses.push(builder.finish().unwrap());
        assert_eq!(witnesses.len(), 2);
        (witnesses, sealer)
    };
    let (witnesses, mut failed) = prepare();
    for witness in witnesses.into_iter().rev() {
        assert!(matches!(
            failed.prove(witness),
            Err(ChunkingError::Dimension)
        ));
    }
    let (witnesses, mut sealer) = prepare();
    let terminal = ChunkWitness {
        statement: witnesses[1].statement.clone(),
        witness: witnesses[1].witness.clone(),
        snapshot_out: None,
        admission: None,
    };
    let mut run = Run::new(&e.preprocessing, &e.statement, 2);
    for witness in witnesses {
        let output = sealer.prove(witness).unwrap();
        run.chunks.push(output.chunk);
        run.certificates.extend(output.certificate);
    }
    let _ = run.joined();
    assert!(matches!(
        sealer.prove(terminal),
        Err(ChunkingError::Dimension)
    ));
}

// keep: (a) certificates proved on a worker arrive one chunk late and still join
#[test]
fn deferred_snapshot_certificates_join_after_the_terminal_proof() {
    let e = rv64i(ProgramMode::Public);
    let builder = e.builder(LOG_10, None);
    let (mut builder, mut sealer) = builder.into_prover(backend()).into_parts();
    let worker = CertificateWorker::new().unwrap();
    let mut run = Run::new(&e.preprocessing, &e.statement, 4);
    let mut pending = None;
    let mut seal = |witness| {
        let proof = sealer
            .prove_with_certificate_worker(witness, &worker)
            .unwrap();
        if let Some(previous) = pending.replace(proof) {
            let output = previous.finish().unwrap();
            run.chunks.push(output.chunk);
            run.certificates.extend(output.certificate);
        }
    };
    for &fact in &e.facts {
        builder.push(fact).unwrap().into_iter().for_each(&mut seal);
    }
    seal(builder.finish().unwrap());
    let terminal = pending.unwrap().finish().unwrap();
    run.chunks.push(terminal.chunk);
    run.certificates.push(terminal.certificate.unwrap());
    assert_eq!(run.chunks.len(), 4);
    let _ = run.joined();
}

// keep: (c) executable cuts match serial witnesses, and the supplied route preserves stall chunks
#[test]
fn eight_padded_emulator_chunks_prove_and_join_without_retaining_witnesses() {
    for (input, log_t, source_chunks, stall_chunks) in [(128, 7, 8, 0), (8, 4, 5, 3)] {
        prove_padded_emulator_chunks(input, log_t, source_chunks, stall_chunks);
    }
}

fn prove_padded_emulator_chunks(
    input: u64,
    log_t: u8,
    expected_source_chunks: usize,
    expected_stall_chunks: usize,
) {
    let elf = include_bytes!("../../fixtures/real/input-loop.elf");
    let inputs = input.to_le_bytes();
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: None,
    };
    let program = preprocess(elf, memory, DecodeMode::Strict).unwrap();
    let config = program.memory_config;
    let entry_pc = program.entry_pc;
    let p = Preprocessing::admitted(
        program.bytecode,
        program.image,
        MachineConfig::default(),
        (),
        &Admission::chunk_fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        entry_pc,
    )
    .unwrap();
    let image = p.image();
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf.to_vec(),
        p.bytecode().configuration().source_profile(),
    );
    let statement = Statement {
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(&config).unwrap(),
            inputs: inputs.to_vec(),
            outputs: (input * (input - 1) / 2).to_le_bytes().to_vec(),
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let exponent = TraceExponent::try_from(u64::from(log_t)).unwrap();
    let build = || builder(&p, &statement, exponent, None).unwrap();
    let mut prover = build().into_prover(backend());
    let mut run = Run::new(&p, &statement, 8);
    let sink = IncrementalAdapter::new(
        p.bytecode(),
        &image,
        statement.device.memory_layout.clone(),
        entry_pc,
        |fact| {
            if let Some(output) = prover.push(fact).map_err(FactEmissionError::Destination)? {
                run.chunks.push(output.chunk);
                run.certificates.extend(output.certificate);
            }
            Ok(())
        },
    )
    .unwrap();
    let tracer = SourceTracerBackend::default();
    let serial = trace_adapt(
        elf,
        &inputs,
        &config,
        DecodeMode::Strict,
        p.bytecode(),
        &image,
        entry_pc,
    )
    .unwrap()
    .trace;
    let facts = &serial.facts[..serial.source_rows];
    let serial = cut(&p, &statement, exponent, facts, None).unwrap();
    let inputs = TraceInputs::new(inputs.to_vec(), Vec::new(), Vec::new(), config);
    let fused = expand_chunks(build(), &tracer, &source, inputs.clone(), |scout| {
        assert_eq!(scout.device(), &statement.device);
    });
    assert_chunks_match_serial(&fused, &serial.chunks);
    let actual = tracer
        .with_streaming_rows(NonZeroUsize::new(1 << log_t).unwrap())
        .trace_into(&source, inputs, sink)
        .unwrap();
    assert_eq!(actual.device, statement.device);
    assert_eq!(actual.trace.padded_rows, 8 << log_t);
    let source_chunks = actual.trace.source_rows.div_ceil(1 << log_t);
    let padded_chunks = actual.trace.padded_rows >> log_t;
    assert_eq!(source_chunks, expected_source_chunks);
    assert_eq!(padded_chunks - source_chunks, expected_stall_chunks);
    assert!(actual.trace.source_rows < actual.trace.padded_rows);
    let last = prover.finish().unwrap();
    run.chunks.push(last.chunk);
    run.certificates.extend(last.certificate);
    assert_eq!(run.chunks.len(), 8);
    let _ = run.joined();
}
