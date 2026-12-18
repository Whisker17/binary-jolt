//! A field pair at the natural boundary completes in the same chunk.
use super::integer::prove;
use super::*;
use crate::segment_columns::{assert_chunks_match_serial, expand_chunks};
use binary_jolt_arith::{Layout, TraceExponent};
use binary_jolt_isa::Stride;
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::continuation::ChunkBuilder;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
use binary_jolt_verifier::verifier::{verify, Chunk, VerifyRequest};
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    continuation::{Continuation, Role},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, PREFIX_BYTES},
    join::{ChunkProof, ExecutionStatement},
    key::ProgramKey,
    transcript::Identity,
};
use jolt_program::execution::{JoltProgram, TraceInputs};

/// A field program whose `calls` FMUL128 calls, at most 60, all compute the
/// same product. No-ops fill the remaining cycles to keep the same chunk boundaries.
pub(super) fn field_program(configuration: Configuration, start: usize) -> Traced {
    field_program_with_source(configuration, 60, start).0
}

fn field_program_with_source(
    configuration: Configuration,
    calls: usize,
    start: usize,
) -> (Traced, Vec<u8>, MemoryConfig) {
    let config = MemoryConfig {
        max_output_size: 32,
        ..memory_config()
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let mut words = vec![
        asm::addi(2, 0, 3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 5),
        asm::addi(5, 0, 2),
    ];
    words.resize(start, asm::addi(0, 0, 0));
    // FMUL128 x8:x9, x2:x3, x4:x5.
    words.extend(std::iter::repeat_n(0xc041_040b, calls));
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 120 - calls));
    if configuration.m() {
        words.extend([family::mul(10, 2, 4), family::div(11, 10, 2)]);
    }
    if configuration.zicclsm() {
        load_address(&mut words, 18, DATA);
        // Accesses stay within one word so the chunk route can prove them.
        words.extend([asm::sw(18, 8, 1), asm::lw(12, 18, 1)]);
    }
    load_address(&mut words, 18, memory.output_start);
    words.extend([asm::sd(18, 8, 0), asm::sd(18, 9, 8)]);
    if configuration.m() {
        words.extend([asm::sd(18, 10, 16), asm::sd(18, 11, 24)]);
    }
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mut program =
        preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
    let original = program.bytecode.clone();
    assert_eq!(original.decoded_rows().len(), original.extent() as usize);
    program.bytecode = program.bytecode.with_continuations().unwrap();
    assert_eq!(
        program.bytecode.pad_index(),
        Some(original.extent() as usize)
    );
    assert!(program.bytecode.check_pad_predecessors());
    for (index, row) in original
        .rows()
        .iter()
        .enumerate()
        .filter(|(_, row)| row.mode.is_some())
    {
        assert_eq!(program.bytecode.rows().get(index), Some(row));
    }
    let output = crate::segment_replay::trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    // (3 + x^64)(5 + 2*x^64) = 15 + 3*x^64 + 2*x^128;
    // x^128 = x^7 + x^2 + x + 1, so the low word is 0x101.
    let expected = if configuration.m() {
        vec![0x101, 3, 15, 5]
    } else {
        vec![0x101, 3]
    };
    assert_eq!(output.device.output_words_le(), expected);
    if configuration.zicclsm() {
        assert_eq!(output.trace.unaligned_accesses, 2);
        assert_eq!(output.trace.slow_path_cycles, 0);
        assert_eq!(output.trace.straddles, []);
    }
    (
        Traced {
            entry_pc: program.entry_pc,
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            bytecode: program.bytecode,
            image: program.image,
            execution: output.trace,
        },
        elf,
        program.memory_config,
    )
}

// keep: (c) one cycle suffices for the last pair in a chunk and carries both halves
#[test]
fn field_pairs_avoid_cuts_and_join_in_both_modes() {
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    for configuration in [
        gf,
        gf.with(Addon::M),
        gf.with(Addon::Zicclsm),
        gf.with(Addon::M).with(Addon::Zicclsm),
    ] {
        let (traced, elf, config) = field_program_with_source(configuration, 60, 63);
        let source = JoltProgram::from_elf_bytes_with_profile(
            elf,
            configuration.source_profile().base_isa(),
        );
        let first = traced.execution.facts.get(63).unwrap();
        let second = traced.execution.facts.get(64).unwrap();
        let origin = traced
            .bytecode
            .rows()
            .get(first.bytecode_index as usize)
            .unwrap();
        assert_eq!(origin.mode, Some(Mode::Gf(0)));
        assert!(Stride::FULL.is_text_pc(origin.pc));
        assert_eq!(first.next_pc, origin.pc + 4);
        assert_eq!(
            traced.bytecode.pc_at_index(second.bytecode_index as usize),
            Some(first.next_pc)
        );
        assert_eq!(second.next_pc, origin.pc + 8);
        assert_eq!(traced.execution.gf_pairs.len(), 60);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (preprocessing, _) = traced_fixture::<WhirBits>(&traced, mode);
            if let Some(key) = preprocessing.key() {
                let bytes = key.to_bytes();
                let decoded = ProgramKey::<WhirBits>::from_bytes_descriptor(
                    &(),
                    key.descriptor_digest(),
                    &bytes,
                    preprocessing.verifier().admission(),
                )
                .unwrap();
                assert_eq!(decoded.to_bytes(), bytes);
                assert_eq!(decoded.digest(), key.digest());
            }
            let non_gf = if configuration.zicclsm() {
                zicclsm()
            } else {
                Configuration::RV64I
            };
            let layout = Layout::new_with_configuration(
                traced.bytecode.log_K(),
                non_gf.min_log_ram(),
                traced.bytecode.lowest_address(),
                non_gf,
            )
            .unwrap();
            let foreign_source =
                decode_instruction(0x6f, RAM_START_ADDRESS, false, &Profile::RV64I).unwrap();
            let mut bytecode = Bytecode::preprocess(&[foreign_source], &layout).unwrap();
            if non_gf.ap() {
                bytecode = bytecode.with_continuations().unwrap();
            }
            let foreign = ProverPreprocessing::<WhirBits>::admitted(
                bytecode,
                traced.image.clone(),
                MachineConfig {
                    program: mode,
                    ..MachineConfig::default()
                },
                (),
                &Admission::chunk_fixture::<WhirBits>(non_gf, mode),
                traced.entry_pc,
            )
            .unwrap();
            let backend =
                SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
                    .with_misaligned_accesses(configuration.zicclsm());
            let execution = &traced.execution;
            let facts = &execution.facts[..execution.source_rows];
            let parameters = preprocessing.registered_parameters().unwrap();
            let mut serial = ChunkBuilder::new(
                &preprocessing,
                &traced.statement,
                TraceExponent::literal::<6>(),
                None,
                &parameters,
            )
            .unwrap()
            .with_captured_records(
                execution.precompile_records.clone().unwrap_or_default(),
                execution.gf_pairs.clone(),
            )
            .with_validated_trace_and_ports(facts, &execution.ports, &execution.straddles)
            .unwrap();
            serial
                .queue_ports(&execution.ports, &execution.straddles)
                .unwrap();
            let serial = serial.collect_chunks(facts).unwrap();
            let mut prepared = expand_chunks(
                ChunkBuilder::new(
                    &preprocessing,
                    &traced.statement,
                    TraceExponent::literal::<6>(),
                    None,
                    &parameters,
                )
                .unwrap(),
                &backend,
                &source,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config),
                |scout| {
                    assert_eq!(scout.device(), &traced.statement.device);
                    assert_eq!(scout.checkpoint().pc, execution.final_pc());
                },
            );
            assert_chunks_match_serial(&prepared, &serial.chunks);
            let mut snapshots = Vec::new();
            for chunk in &mut prepared {
                snapshots.extend(chunk.snapshot_out.take());
            }
            let count = prepared.len();
            assert!((3..=8).contains(&count));
            let block = prepared[0].statement.continuation.as_ref().unwrap();
            assert_eq!(block.t_c(), Some(64));
            assert_eq!(block.pc_out(), Some(first.next_pc));
            let mut registers = vec![0; configuration.register_count()];
            registers[2..6].copy_from_slice(&[3, 1, 5, 2]);
            registers[8..10].copy_from_slice(&[0x101, 3]);
            assert_eq!(block.r_out(), Some(registers.as_slice()));
            assert_eq!(prepared[1].witness.initial_registers(), registers);
            assert_eq!(prepared[1].witness.initial_ram(), traced.image);
            let end = traced.image.last().unwrap().0 as usize + 1;
            let mut ram = vec![0; end];
            for &(word, value) in &traced.image {
                ram[word as usize] = value;
            }
            assert_eq!(
                snapshots[0].identity(),
                Snapshot::commit(&ram).unwrap().identity()
            );
            let foreign_families = if non_gf.zicclsm() { 2 } else { 0 };
            let mut chunks = Vec::new();
            let mut receipts = Vec::new();
            let mut descriptors = Vec::new();
            for (index, chunk) in prepared.into_iter().enumerate() {
                let role = chunk.statement.continuation.as_ref().unwrap().role();
                assert_eq!(
                    role,
                    if index == 0 {
                        Role::First
                    } else if index + 1 == count {
                        Role::Last
                    } else {
                        Role::Middle
                    }
                );
                let proof = prove(
                    &preprocessing,
                    &chunk.statement,
                    &chunk.witness,
                    &BinaryJoltBackend::optimized(),
                )
                .unwrap();
                let header = inspect(&proof, preprocessing.verifier(), &chunk.statement).unwrap();
                assert!(matches!(
                    CheckedInputs::of_header(
                        foreign.verifier(),
                        &chunk.statement,
                        header.log_T(), header.log_K_ram(),
                        header.exponents(),
                        header.final_pc(),
                    ),
                    Err(BinaryJoltVerifierError::FamilyExponentCount { families, .. })
                        if families == foreign_families
                ));
                let mut wrong = proof.clone();
                if configuration.m() {
                    assert!(matches!(
                        inspect_checked(&wrong, foreign.verifier(), &chunk.statement),
                        Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                            FormatError::DisallowedKind(kind)
                        ))) if kind == ProofKind::Integer as u8
                    ));
                    // Reach the independent registration check on the native route.
                    wrong[PREFIX_BYTES - 1] = ProofKind::RegisteredNative as u8;
                }
                assert!(matches!(
                    inspect_checked(&wrong, foreign.verifier(), &chunk.statement),
                    Err(BinaryJoltVerifierError::ProofDecode(
                        ProofDecodeError::Descriptor(DomainError::Context("header registration"))
                    ))
                ));
                descriptors.push(header.exponents().to_vec());
                let proof = integer::roundtrip(&preprocessing, &chunk.statement, &proof);
                if index == 0 {
                    let mut split = chunk.statement.clone();
                    if let Some(Continuation::First { t_c, pc_out, .. }) = &mut split.continuation {
                        *t_c = 64;
                        *pc_out = first.next_pc | 1;
                    }
                    assert!(matches!(
                        verify(VerifyRequest::chunk_bytes(
                            preprocessing.verifier(),
                            &split,
                            &proof,
                            Chunk::default()
                        )),
                        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
                    ));
                }
                receipts.push(
                    verify(VerifyRequest::chunk_bytes(
                        preprocessing.verifier(),
                        &chunk.statement,
                        &proof,
                        Chunk::default(),
                    ))
                    .unwrap(),
                );
                chunks.push(ChunkProof {
                    statement: chunk.statement,
                    proof,
                });
            }
            assert!(descriptors
                .windows(2)
                .any(|pair| pair.first() != pair.last()));
            let digest = preprocessing.verifier().snapshot_key_digest();
            let certificates = certify::certify(
                snapshots,
                &receipts,
                Identity::from_preprocessing(preprocessing.verifier(), parameters.id()),
                digest,
            );
            compose(
                FlatDecoded::new(
                    preprocessing.verifier(),
                    &ExecutionStatement {
                        statement: traced.statement.clone(),
                        n_max: count as u32,
                    },
                    &chunks,
                    &certificates,
                ),
                NoObserver,
            )
            .unwrap();
        }
    }
}
