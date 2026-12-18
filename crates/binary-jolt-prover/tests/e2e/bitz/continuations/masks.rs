//! Chunk runs of every integer mask, and records on both sides of a cut.
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, KeccakCall, TraceExponent};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, continuation::ChunkBuilder, test_programs::asm,
};
use binary_jolt_verifier::{
    admission::descriptor::{rows, DomainError},
    continuation::Continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    join::{compose, FlatDecoded, JoinError, NoObserver},
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;

use crate::bitz::{
    fixture::binary_word,
    support::{
        chunks::{address, Fixture},
        guest::{finish, instruction, isa, operands},
        MODES, RV64IM,
    },
};

#[derive(Clone, Copy)]
enum IntegerRows {
    Empty,
    Multiply,
    MultiplyAndDivide,
}

fn mask_words(configuration: Configuration, integer: IntegerRows, log_t: u8) -> Vec<u32> {
    let mut words = operands(3, 5);
    words.extend([asm::addi(3, 0, 1), asm::addi(5, 0, 2)]);
    if configuration.xkeccak() {
        address(&mut words, 10, RAM_START_ADDRESS + 0x3000);
        words.extend([asm::addi(11, 10, 256), asm::addi(12, 10, 512)]);
    }
    words.resize((1_usize << log_t) - 1, asm::addi(0, 0, 0));
    if configuration.xkeccak() {
        words.push(KeccakCall::KeccakFXor.word());
    }
    match integer {
        IntegerRows::Empty => words.push(asm::addi(17, 0, 5)),
        IntegerRows::Multiply => {
            words.extend([binary_word(0x33, 1, 0, 16, 2, 4), asm::addi(17, 16, -10)]);
        }
        IntegerRows::MultiplyAndDivide => words.extend([
            binary_word(0x33, 1, 0, 16, 2, 4),
            binary_word(0x33, 1, 5, 17, 16, 2),
        ]),
    }
    if configuration.xgf128() {
        for flavour in 0..3 {
            words.push(binary_word(0xb, 0x60, flavour, 8, 2, 4));
        }
    }
    if configuration.zbc() {
        for flavour in [1, 3, 2] {
            words.push(binary_word(0x33, 5, flavour, 13, 2, 4));
        }
    }
    if configuration.zicclsm() {
        address(&mut words, 18, RAM_START_ADDRESS + 0x3000);
        words.extend([asm::addi(19, 0, 7), asm::sh(18, 19, 3), asm::lh(19, 18, 3)]);
    }
    finish(&mut words, 17);
    words
}

#[test]
fn chunks_prove_every_m_mask_with_real_enabled_addons_in_both_modes() {
    let configurations: Vec<_> = Configuration::ALL.into_iter().filter(|c| c.m()).collect();
    assert_eq!(configurations.len(), 16);
    for configuration in configurations {
        for mode in MODES {
            let fixture = Fixture::new(
                &mask_words(configuration, IntegerRows::Multiply, 10),
                configuration,
                mode,
                10,
            );
            assert_eq!(fixture.statement.device.outputs, 5_u64.to_le_bytes());
            let witnesses = fixture.witnesses();
            assert_eq!(witnesses.chunks.len(), 2);
            let first = witnesses.chunks[0].statement.continuation.as_ref().unwrap();
            assert_eq!(first.t_c(), Some(1024));
            let last = witnesses.chunks.last().unwrap();
            if configuration.zicclsm() {
                assert_eq!(last.witness.final_registers()[19], 7);
            }
            let run = fixture.prove();
            assert_eq!(
                run.chunks
                    .iter()
                    .map(|chunk| fixture.counts(chunk))
                    .map(|p| p.iter().sum::<u64>())
                    .sum::<u64>(),
                1
            );
            assert_eq!(
                run.chunks.iter().filter(|c| fixture.has_binary(c)).count(),
                usize::from(configuration.xgf128() || configuration.zbc())
            );
            assert_eq!(fixture.has_keccak(&run.chunks[0]), configuration.xkeccak());
            assert!(!fixture.has_keccak(&run.chunks[1]));
        }
    }
}

#[test]
fn all_on_chunks_prove_empty_integer_sections_beside_real_addons() {
    for mode in MODES {
        let configuration = Configuration::ALL_ON;
        let fixture = Fixture::new(
            &mask_words(configuration, IntegerRows::Empty, 7),
            configuration,
            mode,
            7,
        );
        assert_eq!(fixture.statement.device.outputs, 5_u64.to_le_bytes());
        let run = fixture.prove();
        assert_eq!(run.chunks.len(), 2);
        assert!(run
            .chunks
            .iter()
            .all(|chunk| fixture.counts(chunk) == [0; 13]
                && fixture
                    .checked(chunk)
                    .prepared_integer()
                    .unwrap()
                    .plan()
                    .is_none()));
        assert!(run.chunks.iter().any(|chunk| fixture.has_binary(chunk)));
        assert!(fixture.has_keccak(&run.chunks[0]));
    }
}

#[test]
fn chunks_with_integer_and_keccak_verify_in_both_modes() {
    let configuration = RV64IM.with(Addon::Xkeccak);
    let log_t = 7;
    let mut words = mask_words(configuration, IntegerRows::MultiplyAndDivide, log_t);
    words.insert((1 << log_t) - 1, asm::addi(0, 0, 0));
    for mode in MODES {
        let fixture = Fixture::new(&words, configuration, mode, log_t);
        let run = fixture.prove();
        let last = run.chunks.last().unwrap();
        assert!(fixture.has_keccak(last));
        assert_eq!(fixture.counts(last).iter().sum::<u64>(), 2);
    }
}

#[test]
fn zbc_cuts_keep_whole_instructions_for_every_flavour_and_mode() {
    let configuration = RV64IM.with(Addon::Zbc);
    for mode in MODES {
        for flavour in [1, 2, 3] {
            for start in [127, 128, 129] {
                let mut words = operands(3, 5);
                words.push(instruction(MOpcode::MUL, 10));
                words.resize(start, asm::addi(0, 0, 0));
                words.push(binary_word(0x33, 5, flavour, 8, 2, 4));
                finish(&mut words, 8);
                let fixture = Fixture::new(&words, configuration, mode, 7);
                // The carryless product 3 * 5 is 15; both upper windows are zero.
                let expected = if flavour == 1 { 15_u64 } else { 0 };
                assert_eq!(fixture.statement.device.outputs, expected.to_le_bytes());
                assert!(fixture
                    .preprocessing
                    .program()
                    .metadata()
                    .pad_index
                    .is_none());
                let witnesses = fixture.witnesses();
                assert_eq!(witnesses.chunks.len(), 2);
                assert_eq!(
                    witnesses.chunks[0]
                        .statement
                        .continuation
                        .as_ref()
                        .unwrap()
                        .t_c(),
                    Some(128)
                );
                let at_cut = if start < 128 { expected } else { 0 };
                assert_eq!(witnesses.chunks[0].witness.final_registers()[8], at_cut);
                assert_eq!(witnesses.chunks[1].witness.initial_registers()[8], at_cut);
                assert_eq!(witnesses.chunks[1].witness.final_registers()[8], expected);
                let run = fixture.prove();
                assert_eq!(fixture.has_binary(&run.chunks[0]), start < 128);
                assert_eq!(fixture.has_binary(&run.chunks[1]), start >= 128);
                assert_eq!(fixture.counts(&run.chunks[0]).iter().sum::<u64>(), 1);
                assert_eq!(fixture.counts(&run.chunks[1]), [0; 13]);
            }
        }
    }
}

#[test]
fn one_record_for_every_opcode_carries_its_result_into_an_empty_last_chunk() {
    let configuration = RV64IM;
    for mode in MODES {
        for opcode in MOpcode::ALL {
            for start in [15, 16, 17] {
                let mut words = operands(-21, 3);
                words.resize(start, asm::addi(0, 0, 0));
                words.push(instruction(opcode, 10));
                finish(&mut words, 10);
                let fixture = Fixture::new(&words, configuration, mode, 4);
                let expected = isa(opcode, (-21_i64) as u64, 3);
                assert_eq!(fixture.statement.device.outputs, expected.to_le_bytes());
                let witnesses = fixture.witnesses();
                let at_cut = if start < 16 { expected } else { 0 };
                assert_eq!(witnesses.chunks[0].witness.final_registers()[10], at_cut);
                assert_eq!(witnesses.chunks[1].witness.initial_registers()[10], at_cut);
                let run = fixture.prove();
                assert_eq!(run.chunks.len(), 2);
                let active = usize::from(start >= 16);
                let empty = &run.chunks[1 - active];
                let nonempty = &run.chunks[active];
                let records = fixture.counts(nonempty);
                assert_eq!(records[opcode as usize], 1);
                assert_eq!(records.iter().sum::<u64>(), 1);
                assert_eq!(
                    fixture
                        .checked(nonempty)
                        .families()
                        .integer_placement()
                        .unwrap()
                        .log_records(),
                    Some(0)
                );
                assert_eq!(fixture.counts(empty), [0; 13]);
                assert!(fixture
                    .checked(empty)
                    .prepared_integer()
                    .unwrap()
                    .plan()
                    .is_none());
            }
        }
    }
}

#[test]
fn heterogeneous_integer_chunks_reject_cross_chunk_proof_replay() {
    let configuration = RV64IM;
    for mode in MODES {
        let mut words = operands(-21, 3);
        for _ in 0..4 {
            words.extend(
                MOpcode::ALL
                    .into_iter()
                    .map(|opcode| instruction(opcode, 17)),
            );
        }
        finish(&mut words, 17);
        let fixture = Fixture::new(&words, configuration, mode, 4);
        let expected = isa(*MOpcode::ALL.last().unwrap(), (-21_i64) as u64, 3);
        assert_eq!(fixture.statement.device.outputs, expected.to_le_bytes());
        let run = fixture.prove();
        if let Some(program) = fixture.preprocessing.program().public() {
            let production = VerifierPreprocessing::<WhirBits>::public(
                program.clone(),
                (),
                fixture.preprocessing.verifier().admission(),
            );
            let execution = fixture.execution(4);
            assert!(matches!(
                compose(FlatDecoded::new(&production, &execution, &run.chunks, &run.certificates), NoObserver),
                Err(JoinError::Chunk { chunk: 0, source })
                    if matches!(*source, BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(DomainError::NotAdmitted)))
            ));
        }
        assert_eq!(run.chunks.len(), 4);
        for opcode in MOpcode::ALL {
            assert_eq!(
                run.chunks
                    .iter()
                    .map(|chunk| fixture.counts(chunk))
                    .map(|integer| integer[opcode as usize])
                    .sum::<u64>(),
                4
            );
        }
        assert!(run
            .chunks
            .iter()
            .map(|chunk| fixture.counts(chunk))
            .all(|integer| integer.iter().filter(|&&count| count != 0).count() > 1));
        assert!(fixture
            .verify(&run.chunks[2].statement, &run.chunks[1].proof)
            .is_err());
        let mut replayed = run.chunks[2].proof.clone();
        let integer_payload = |index: usize| {
            run.logs[index]
                .iter()
                .filter(|item| {
                    item.label.starts_with("integer.") || item.label.starts_with("bitz.")
                })
                .map(|item| item.range.clone())
                .collect::<Vec<_>>()
        };
        let from = integer_payload(1);
        let to = integer_payload(2);
        assert!(!from.is_empty() && !to.is_empty());
        let source = from
            .iter()
            .flat_map(|range| run.chunks[1].proof[range.clone()].iter().copied())
            .collect::<Vec<_>>();
        let first = to[0].start;
        let mut cursor = source.as_slice();
        for range in to.into_iter().rev() {
            let start = cursor.len().saturating_sub(range.len());
            let _ = replayed.splice(range, cursor[start..].iter().copied());
            cursor = &cursor[..start];
        }
        let _ = replayed.splice(first..first, cursor.iter().copied());

        assert!(fixture.verify(&run.chunks[2].statement, &replayed).is_err());
    }
}

// keep: (a) the staged non-Keccak stream admits its T22 statement and refuses one past T26
#[test]
fn integer_continuation_row_admits_staged_t22_statements() {
    let configuration = RV64IM.with(Addon::Zicclsm);
    let row = rows::named("integer-continuation-benchmark", configuration, 2).unwrap();
    let words = mask_words(row.fields().configuration, IntegerRows::Multiply, 4);
    let mut fixture = Fixture::with_row(&words, ProgramMode::Committed, 22, &row);
    let parameters = fixture.preprocessing.registered_parameters().unwrap();
    assert!(ChunkBuilder::new(
        &fixture.preprocessing,
        &fixture.statement,
        fixture.log_t,
        None,
        &parameters,
    )
    .is_ok());
    fixture.log_t = TraceExponent::literal::<27>();
    assert!(ChunkBuilder::new(
        &fixture.preprocessing,
        &fixture.statement,
        fixture.log_t,
        None,
        &parameters
    )
    .is_err());
}

#[test]
fn exact_final_cut_keeps_a_full_last_integer_chunk_and_joins() {
    let configuration = RV64IM;
    let mut words = operands(3, 5);
    words.resize(29, asm::addi(0, 0, 0));
    words.push(instruction(MOpcode::MUL, 17));
    finish(&mut words, 17);
    let fixture = Fixture::new(&words, configuration, ProgramMode::Public, 4);
    assert_eq!(fixture.facts.len(), 32);
    let parameters = fixture.preprocessing.registered_parameters().unwrap();
    let backend = BinaryJoltBackend::optimized();
    let mut prover = ChunkBuilder::new(
        &fixture.preprocessing,
        &fixture.statement,
        fixture.log_t,
        None,
        &parameters,
    )
    .unwrap()
    .into_prover(&backend);
    let mut chunks = Vec::new();
    for &fact in &fixture.facts {
        if let Some(proven) = prover.push(fact).unwrap() {
            assert!(proven.certificate.is_none());
            chunks.push(proven.chunk);
        }
    }
    assert_eq!(chunks.len(), 1);
    assert!(matches!(
        chunks[0].statement.continuation.as_ref(),
        Some(Continuation::First { t_c: 16, .. })
    ));
    let terminal = prover.finish().unwrap();
    assert!(matches!(
        terminal.chunk.statement.continuation.as_ref(),
        Some(Continuation::Last { c: 1, .. })
    ));
    let certificate = terminal.certificate.unwrap();
    chunks.push(terminal.chunk);
    compose(
        FlatDecoded::new(
            fixture.preprocessing.verifier(),
            &fixture.execution(2),
            &chunks,
            &[certificate],
        ),
        NoObserver,
    )
    .unwrap();
}
