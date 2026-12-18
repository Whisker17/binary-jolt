//! Single and continuation endpoint checks under admitted configurations.
use super::{
    asm, load_address, memory_config, prove_traced, trace_program, trace_program_under,
    traced_fixture, BinaryJoltBackend, BinaryJoltWitness, Bytecode, CheckedInputs, Configuration,
    MachineConfig, ProgramMode, ProverPreprocessing, TransparentBits, DATA, RAM_START_ADDRESS,
};
use crate::forged::assert_semantic_batch_rejection;
use binary_jolt_arith::{padded_len, CycleFacts, Layout, LayoutError, TraceExponent};
use binary_jolt_isa::decode_instruction;
use binary_jolt_prover::{
    continuation::{chunk_execution, ChunkingError},
    error::BinaryJoltProverError,
    prover::prove,
};
use binary_jolt_verifier::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
use binary_jolt_verifier::admission::{descriptor::DomainError, Admission};
use binary_jolt_verifier::{
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    format::RecordBlock,
    statement::{code_ram_end, Statement},
    verifier::{verify, ByteAdmission, Chunk, Single, VerifyRequest},
};
use common::jolt_device::MemoryLayout;

/// Copies the inputs to `DATA`, runs `nops` no-ops and then `body` at text word
/// `origin`, followed by `jolt.success`.
pub(super) fn ending_in(body: u32, nops: usize) -> (Vec<u32>, usize) {
    let memory = MemoryLayout::try_new(&memory_config()).unwrap();
    let mut words = Vec::new();
    load_address(&mut words, 5, DATA);
    load_address(&mut words, 6, memory.input_start);
    words.extend([
        asm::ld(7, 6, 0),
        asm::sd(5, 7, 0),
        asm::ld(8, 6, 8),
        asm::sd(5, 8, 8),
    ]);
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), nops));
    let origin = words.len();
    words.extend([body, asm::jolt_success()]);
    (words, origin)
}

// keep: (e) fused straddles end at their fall-through and the verifier rejects invalid endpoints
#[test]
fn fused_straddles_end_at_their_fall_through() {
    for body in [
        asm::lh(9, 5, 7),
        asm::lw(9, 5, 5),
        asm::ld(9, 5, 1),
        asm::sd(5, 9, 3),
        asm::lw(0, 5, 6),
    ] {
        let (_, prefix) = ending_in(body, 0);
        let length = (prefix + 1).next_power_of_two();
        let (words, origin) = ending_in(body, length - prefix - 1);
        let traced = trace_program(&words);
        let halt = RAM_START_ADDRESS + 4 * (origin as u64 + 1);
        assert_eq!(traced.execution.straddles.len(), 1);
        assert_eq!(traced.execution.source_rows, length);
        assert_eq!(traced.execution.facts.len(), length);
        assert_eq!(traced.execution.facts.len(), length);
        let straddle = traced.execution.facts[length - 1];
        assert_eq!(straddle.bytecode_index as usize, origin);
        assert_eq!(straddle.next_pc, halt);
        assert_eq!(traced.execution.final_pc(), halt);

        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (preprocessing, witness) = traced_fixture::<TransparentBits>(&traced, mode);
            let mut proof = prove(
                &preprocessing,
                &traced.statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &traced.statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();

            let header =
                crate::inspect(&proof, preprocessing.verifier(), &traced.statement).unwrap();
            let log_K_ram = header.log_K_ram();
            let pc = REGISTERED_PREFIX_BYTES + 2 + RecordBlock::All.encoded_len(header.records());
            assert_eq!(&proof[pc..pc + 8], &halt.to_le_bytes());
            let misaligned = halt + 1;
            assert!(matches!(
                CheckedInputs::of_statement(&preprocessing, &traced.statement, TraceExponent::try_from(u64::from(traced.execution.log_T())).unwrap(), log_K_ram, misaligned),
                Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc }) if final_pc == misaligned
            ));
            proof[pc..pc + 8].copy_from_slice(&misaligned.to_le_bytes());
            assert!(matches!(
                verify(VerifyRequest::bytes(preprocessing.verifier(), &traced.statement, &proof, ByteAdmission::Execution,Single::default())),
                Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc }) if final_pc == misaligned
            ));

            let past_bytecode = traced.bytecode.pc_base() + 4 * (1 << traced.bytecode.log_K());
            assert!(matches!(
                CheckedInputs::of_statement(&preprocessing, &traced.statement, TraceExponent::try_from(u64::from(traced.execution.log_T())).unwrap(), log_K_ram, past_bytecode),
                Err(BinaryJoltVerifierError::FinalPcPastRange { final_pc, .. }) if final_pc == past_bytecode
            ));
            proof[pc..pc + 8].copy_from_slice(&past_bytecode.to_le_bytes());
            assert!(matches!(
                verify(VerifyRequest::bytes(preprocessing.verifier(), &traced.statement, &proof, ByteAdmission::Execution,Single::default())),
                Err(BinaryJoltVerifierError::FinalPcPastRange { final_pc, .. }) if final_pc == past_bytecode
            ));
        }
    }
}

/// A run of `n` real rows proves at `padded_len(n)` in both modes, and its
/// stall rows repeat the halt: a halt at the entry PC (`n = 0`, `T = 2`) and
/// `n = 2^4 - 1`, `2^4` and `2^4 + 1`.
#[test]
fn runs_prove_at_their_padded_length_with_stalls_at_the_halt() {
    for n in [0, 15, 16, 17] {
        let mut words = vec![asm::addi(0, 0, 0); n];
        words.push(asm::jolt_success());
        let traced = trace_program_under(&words, Configuration::RV64I);
        let halt = RAM_START_ADDRESS + 4 * n as u64;
        let rows = padded_len(n).unwrap();
        assert_eq!(traced.execution.final_pc(), halt);
        assert_eq!(traced.execution.facts.len(), rows, "n = {n}");
        assert_eq!(1_usize << traced.execution.log_T(), rows);
        let halt_index = traced.bytecode.index_of_pc(halt).unwrap();
        let (real, stalls) = traced.execution.facts.split_at(n);
        assert!(real
            .iter()
            .all(|fact| fact.bytecode_index as usize != halt_index));
        let stall = CycleFacts::stall(&traced.bytecode, halt).unwrap();
        assert_eq!(stall.bytecode_index as usize, halt_index);
        assert_eq!(stall.next_pc, halt);
        assert!(stalls.iter().all(|fact| *fact == stall), "n = {n}");
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let _ = prove_traced::<TransparentBits>(&traced, mode);
        }
    }
}

/// `AUIPC` with offsets `-2^31` and `2^31 - 2^12` executes at the first text PC
/// in both modes. At the last text PC, it falls through past the text; the codec
/// encodes that row and both verifiers weigh it (bytecode-lanes AC5).
#[test]
fn auipc_extreme_offsets_execute_first_and_encode_last_text_pc() {
    let [low, high] = [-(1_i64 << 31), (1 << 31) - (1 << 12)];
    let auipc = |offset: i64| asm::auipc(5, (offset >> 12) as i32);
    for (first, last) in [(low, high), (high, low)] {
        let words = [auipc(first), asm::jolt_success(), auipc(last)];
        let traced = trace_program_under(&words, Configuration::RV64I);
        for (word, offset) in [(0, first), (2, last)] {
            let pc = RAM_START_ADDRESS + 4 * word;
            let index = traced.bytecode.index_of_pc(pc).unwrap();
            let row = traced.bytecode.rows()[index];
            assert_eq!(row.pc_plus_imm, pc.wrapping_add_signed(offset));
        }
        assert_eq!(
            traced.bytecode.decoded_rows().last().unwrap().pc,
            RAM_START_ADDRESS + 8
        );
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let _ = prove_traced::<TransparentBits>(&traced, mode);
        }
    }
}

/// Only a Last chunk binds the panic bit. Under the bit that a `jolt.success`
/// run does not claim, its First and Middle chunks prove and verify, the
/// checked prover refuses the Last chunk, and the verifier rejects its proof.
#[test]
fn only_the_last_chunk_binds_the_panic_bit() {
    let n = 40;
    let mut words = vec![asm::addi(0, 0, 0); n];
    words.push(asm::jolt_success());
    let traced = trace_program_under(&words, Configuration::RV64I);
    let halt = traced.execution.final_pc();
    let backend = BinaryJoltBackend::optimized();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let preprocessing = ProverPreprocessing::<TransparentBits>::admitted(
            traced.bytecode.clone(),
            traced.image.clone(),
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            &Admission::chunk_fixture::<TransparentBits>(Configuration::RV64I, mode),
            traced.entry_pc,
        )
        .unwrap();
        let mut statement = Statement {
            ..traced.statement.clone()
        };
        statement.device.panic = true;
        let chunks = chunk_execution(
            &preprocessing,
            &statement,
            TraceExponent::literal::<4>(),
            &traced.execution.facts[..n],
            None,
            &(),
        )
        .unwrap()
        .chunks;
        let roles: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk.statement.continuation.as_ref().unwrap().role())
            .collect();
        assert_eq!(roles, [Role::First, Role::Middle, Role::Last]);
        for (chunk, role) in chunks.iter().zip(roles) {
            let case = format!("{mode:?} {role:?}");
            let prove_chunk = || prove(&preprocessing, &chunk.statement, &chunk.witness, &backend);
            if role == Role::Last {
                assert!(
                    matches!(
                        prove_chunk(),
                        Err(BinaryJoltProverError::Verifier(
                            BinaryJoltVerifierError::FinalPcNotHalt { final_pc }
                        )) if final_pc == halt
                    ),
                    "{case}"
                );
                let proof = crate::forged::nonhalt_through_bytecode(
                    &preprocessing,
                    &chunk.statement,
                    &chunk.witness,
                    None,
                );
                let error = verify(VerifyRequest::chunk_bytes(
                    preprocessing.verifier(),
                    &chunk.statement,
                    &proof,
                    Chunk::default(),
                ))
                .err()
                .unwrap();
                assert_semantic_batch_rejection(&error, "memory.bytecode", &case);
            } else {
                let proof = prove_chunk().unwrap_or_else(|error| panic!("{case}: {error}"));
                let verified = verify(VerifyRequest::chunk_bytes(
                    preprocessing.verifier(),
                    &chunk.statement,
                    &proof,
                    Chunk::default(),
                ));
                assert!(verified.is_ok(), "{case}: {:?}", verified.err());
            }
        }
    }
}

#[test]
fn single_rejects_a_text_successor_that_is_not_a_halt() {
    let body = asm::jal(0, 4);
    let (_, prefix) = ending_in(body, 0);
    let length = prefix.next_power_of_two();
    let (words, _) = ending_in(body, length - prefix);
    let traced = trace_program(&words);
    let successor = RAM_START_ADDRESS + 4 * length as u64;
    assert_eq!(traced.execution.facts[length - 1].next_pc, successor);
    let statement = Statement { ..traced.statement };
    let backend = BinaryJoltBackend::optimized();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let preprocessing = ProverPreprocessing::<TransparentBits>::new(
            traced.bytecode.clone(),
            traced.image.clone(),
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            traced.entry_pc,
        )
        .unwrap();
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::try_from(u64::from(length.trailing_zeros())).unwrap(),
            traced.execution.log_K_ram,
            successor,
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &traced.execution.facts[..length],
            preprocessing.initial_ram(&checked),
        )
        .unwrap();
        witness.check_outputs(&checked).unwrap();
        let prove_single = || prove(&preprocessing, &statement, &witness, &backend);
        assert!(prove_single().is_err());
        if mode == ProgramMode::Committed {
            let proof =
                crate::forged::nonhalt_through_bytecode(&preprocessing, &statement, &witness, None);
            assert_eq!(
                crate::inspect(&proof, preprocessing.verifier(), &statement)
                    .unwrap()
                    .final_pc(),
                successor
            );
            let error = verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap_err();
            assert_semantic_batch_rejection(&error, "memory.bytecode", "single nonhalt committed");
        }
    }
}

#[test]
fn canonical_halt_encodings_for_single_and_last() {
    let configuration = Configuration::RV64I;
    let success = asm::jolt_success();
    let (_, prefix) = ending_in(success, 0);
    let length = prefix.next_power_of_two();
    let (mut words, _) = ending_in(success, length - prefix);
    let traced = trace_program_under(&words, configuration);
    let ordinary = RAM_START_ADDRESS + 4 * length as u64;
    assert_eq!(traced.execution.facts.len(), length);
    assert_eq!(traced.execution.final_pc(), ordinary);
    words.truncate(length + 1);
    let layout = Layout::new_with_configuration(
        words.len().next_power_of_two().ilog2() as usize,
        usize::from(traced.execution.log_K_ram),
        traced.bytecode.lowest_address(),
        configuration,
    )
    .unwrap();
    let domain_end = traced.bytecode.lowest_address() + (8 << traced.execution.log_K_ram);

    for (word, successor, accepted_panic) in [
        (success, ordinary, Some(false)),
        (asm::ebreak(), ordinary, Some(true)),
        (asm::jal(0, 0), ordinary, None),
        (asm::jal(1, 0), ordinary, None),
        (asm::beq(31, 31, 0), ordinary, None),
        (asm::bge(1, 1, 0), ordinary, None),
        (asm::bgeu(1, 1, 0), ordinary, None),
        (asm::bgeu(0, 0, 0), ordinary, None),
        (asm::ecall(), ordinary, None),
        (asm::bgeu(1, 0, 0), ordinary, None),
        (asm::bgeu(0, 1, 0), ordinary, None),
        (asm::jalr(0, 0, 1024), 1024, None),
        (asm::jalr(0, 0, -1023), u64::MAX - 1023, None),
    ] {
        // No cycle fetches the successor. Relocate the straight-line prefix for
        // JALR, whose absolute target is the signed immediate with bit 0 cleared.
        let pc_base = successor - 4 * length as u64;
        let mut facts = traced.execution.facts.clone();
        for (index, fact) in facts.iter_mut().enumerate() {
            assert_eq!(fact.bytecode_index as usize, index);
            fact.next_pc = pc_base + 4 * (index as u64 + 1);
            if fact.prev_ft2 != 0 {
                fact.prev_ft2 = pc_base + (fact.prev_ft2 - RAM_START_ADDRESS);
            }
        }
        *words.last_mut().unwrap() = word;
        let source: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, &word)| {
                decode_instruction(
                    word,
                    pc_base + 4 * index as u64,
                    false,
                    &configuration.source_profile(),
                )
                .unwrap()
            })
            .collect();
        let bytecode = Bytecode::preprocess(&source, &layout).unwrap();
        let in_ram = (traced.bytecode.lowest_address()..domain_end).contains(&pc_base);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let preprocessing = ProverPreprocessing::<TransparentBits>::admitted(
                bytecode.clone(),
                traced.image.clone(),
                MachineConfig {
                    program: mode,
                    ..MachineConfig::default()
                },
                (),
                &Admission::chunk_fixture::<TransparentBits>(configuration, mode),
                traced.entry_pc,
            )
            .unwrap();
            for (role, log_T) in [
                (Role::Single, length.ilog2() as u8),
                (Role::Last, length.ilog2() as u8 - 1),
            ] {
                for panic in [false, true] {
                    let mut statement = Statement {
                        ..traced.statement.clone()
                    };
                    statement.device.panic = panic;
                    let chunks = chunk_execution(
                        &preprocessing,
                        &statement,
                        TraceExponent::try_from(u64::from(log_T)).unwrap(),
                        &facts,
                        None,
                        &(),
                    );
                    // A JALR self-target lies below 2048, under the lowest RAM address, or
                    // above 2^64 - 2048, where the RAM domain holding the code exceeds every
                    // admitted exponent. Protection could not cover the code in either.
                    if !in_ram {
                        let Err(ChunkingError::Prover(BinaryJoltProverError::Verifier(error))) =
                            chunks
                        else {
                            panic!("{word:#010x}: code outside RAM was chunked");
                        };
                        assert!(
                            if pc_base < traced.bytecode.lowest_address() {
                                matches!(error, BinaryJoltVerifierError::CodeOutsideRam { pc_base: base, .. } if base == pc_base)
                            } else {
                                let end =
                                    code_ram_end(layout.lowest_address(), bytecode.grid()).unwrap();
                                let bits = configuration.ram_exponent([end]).unwrap();
                                assert!(matches!(
                                    Layout::new(layout.log_K_bytecode(), usize::from(bits), layout.lowest_address()),
                                    Err(LayoutError::RamExponentTooLarge { log_K_ram }) if log_K_ram > 32
                                ));
                                matches!(
                                    error,
                                    BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
                                        "RAM"
                                    ))
                                )
                            },
                            "{word:#010x}: {error:?}"
                        );
                        continue;
                    }
                    let terminal = chunks.unwrap().chunks.pop().unwrap();
                    assert_eq!(
                        terminal
                            .statement
                            .continuation
                            .as_ref()
                            .map_or(Role::Single, Continuation::role),
                        role,
                    );
                    assert_eq!(terminal.witness.final_pc(), successor);
                    let case = format!("{word:#010x} {mode:?} {role:?} panic={panic}");
                    let prove_terminal = || {
                        prove(
                            &preprocessing,
                            &terminal.statement,
                            &terminal.witness,
                            &BinaryJoltBackend::optimized(),
                        )
                    };
                    let accepted = accepted_panic == Some(panic);
                    let proof = if accepted {
                        prove_terminal()
                    } else {
                        assert!(
                            matches!(
                                prove_terminal(),
                                Err(BinaryJoltProverError::Verifier(
                                    BinaryJoltVerifierError::FinalPcNotHalt { final_pc }
                                )) if final_pc == successor
                            ),
                            "{case}"
                        );
                        Ok(crate::forged::nonhalt_through_bytecode(
                            &preprocessing,
                            &terminal.statement,
                            &terminal.witness,
                            None,
                        ))
                    }
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let result = if role == Role::Single {
                        verify(VerifyRequest::bytes(
                            preprocessing.verifier(),
                            &terminal.statement,
                            &proof,
                            ByteAdmission::Execution,
                            Single::default(),
                        ))
                    } else {
                        verify(VerifyRequest::chunk_bytes(
                            preprocessing.verifier(),
                            &terminal.statement,
                            &proof,
                            Chunk::default(),
                        ))
                        .map(|_| ())
                    };
                    match (accepted, mode) {
                        (true, _) => assert!(result.is_ok(), "{case}: {result:?}"),
                        (false, ProgramMode::Public) => assert!(
                            matches!(
                                result,
                                Err(BinaryJoltVerifierError::Batch { batch: "memory.bytecode", ref source })
                                    if matches!(source.as_ref(), BinaryJoltVerifierError::FinalPcNotHalt {
                                        final_pc
                                    } if *final_pc == successor)
                            ),
                            "{case}: {result:?}"
                        ),
                        (false, ProgramMode::Committed) => assert!(
                            matches!(
                                result,
                                Err(BinaryJoltVerifierError::Batch { batch: "memory.bytecode", ref source })
                                    if matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch {
                                        batch: "memory.bytecode"
                                    })
                            ),
                            "{case}: {result:?}"
                        ),
                    }
                }
            }
        }
    }
}
