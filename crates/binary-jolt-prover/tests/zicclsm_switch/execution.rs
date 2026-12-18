use crate::{asm, interp::Machine};
use binary_jolt_arith::{family::capacity::RecordType, AccessKind, TraceExponent};
use binary_jolt_kernels::memory::ports::RamPortError;
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits,
    continuation::chunk_execution, error::BinaryJoltProverError, prover::prove,
};
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::verifier::{verify, Chunk, VerifyRequest};

use super::keys::{input, memory, setup, TestedTrace, HEAP, MODES, ZICCLSM};

type Access = fn(u8, u8, i32) -> u32;

// Enumerated by the RV64I instruction widths, independently of the straddle catalogue.
fn access_cases() -> impl Iterator<Item = (Access, u8, i32)> {
    let loads: [(Access, u8, i32); 8] = [
        (asm::lh, 1, 2),
        (asm::lhu, 1, 2),
        (asm::lw, 1, 4),
        (asm::lwu, 1, 4),
        (asm::ld, 1, 8),
        (asm::lh, 0, 2),
        (asm::lw, 0, 4),
        (asm::ld, 0, 8),
    ];
    let stores: [(Access, u8, i32); 3] = [(asm::sh, 3, 2), (asm::sw, 3, 4), (asm::sd, 3, 8)];
    let loads = loads
        .into_iter()
        .flat_map(|(encode, dest, width)| (9 - width..8).map(move |offset| (encode, dest, offset)));
    let stores = stores.into_iter().flat_map(|(encode, source, width)| {
        (9 - width..8).map(move |offset| (encode, source, offset))
    });
    loads.chain(stores)
}

// keep: (c) the production proof binds the interpreter's PC, registers and RAM words
#[test]
fn fused_proof_matches_an_independent_interpreter_on_all_37_pairs() {
    const CASES: usize = 37;
    const CASE_BYTES: usize = 24 * CASES;
    const OUTPUT_BYTES: usize = CASE_BYTES + 8 * 32;

    let memory = memory(OUTPUT_BYTES as u64);
    let mut words = setup(&memory);
    // x12 points to the start of public outputs, just after the input words.
    words.push(asm::addi(12, 4, 32));
    let mut origins = Vec::new();
    for (index, (encode, register, offset)) in access_cases().enumerate() {
        let slot = 16 * index as i32;
        let output = 24 * index as i32;
        words.extend([
            asm::addi(2, 9, slot + offset - 7),
            asm::sd(9, 5, slot),
            asm::sd(9, 6, slot + 8),
            asm::addi(1, 8, 0),
        ]);
        origins.push(words.len());
        let access = if index < 26 {
            let destination = if index == 10 { 2 } else { register };
            encode(destination, 2, 7)
        } else {
            let source = if index == 26 {
                2
            } else if index == 27 {
                0
            } else {
                register
            };
            encode(2, source, 7)
        };
        words.push(access);
        // Publish the final words and this case's load result.
        let result = if index == 10 {
            2
        } else if index < 26 {
            register
        } else {
            1
        };
        words.extend([
            asm::ld(10, 9, slot),
            asm::ld(11, 9, slot + 8),
            asm::sd(12, 10, output),
            asm::sd(12, 11, output + 8),
            asm::sd(12, result, output + 16),
        ]);
    }
    for register in 0..32 {
        words.push(asm::sd(
            12,
            register,
            CASE_BYTES as i32 + 8 * i32::from(register),
        ));
    }
    words.push(asm::jolt_success());
    assert_eq!(origins.len(), CASES);

    let input = input();
    for mode in MODES {
        let trace = TestedTrace::single(&words, ZICCLSM, mode, memory, &input);
        let entry = trace.preprocessing.program().metadata().entry_pc;
        let io = &trace.statement.device.memory_layout;
        let lowest = io.get_lowest_address();
        let text: Vec<_> = (0_u64..)
            .zip(&words)
            .map(|(i, &word)| (entry + 4 * i, word))
            .collect();
        let mut oracle = Machine::new(
            &text,
            entry,
            lowest,
            trace.ram_exponent,
            2 * CASES + OUTPUT_BYTES / 8 + 4,
        )
        .unwrap()
        .with_misaligned_accesses();
        let input_word = io.remapped_word_address(io.input_start).unwrap();
        for (index, &bytes) in input.as_chunks::<8>().0.iter().enumerate() {
            oracle
                .set_ram_word(input_word + index as u64, u64::from_le_bytes(bytes))
                .unwrap();
        }
        oracle.run(words.len() - 1).unwrap();
        let expected_output: Vec<u8> = (0..OUTPUT_BYTES / 8)
            .flat_map(|index| {
                let address = io.output_start + 8 * index as u64;
                let word = oracle.ram_word((address - lowest) / 8).unwrap();
                word.to_le_bytes()
            })
            .collect();
        assert_eq!(trace.statement.device.outputs, expected_output);
        assert_eq!(trace.execution.source_rows, words.len() - 1);
        assert_eq!(
            trace
                .execution
                .straddles
                .iter()
                .map(|row| row.cycle)
                .collect::<Vec<_>>(),
            origins
        );
        let witness = trace.witness();
        assert_eq!(witness.final_registers(), oracle.registers());
        for index in 0..2 * CASES {
            let address = entry + HEAP + 8 * index as u64;
            let word = (address - lowest) / 8;
            assert_eq!(
                witness.final_ram()[word as usize],
                oracle.ram_word(word).unwrap()
            );
        }
        let proof = trace
            .prove_on(&witness, &BinaryJoltBackend::optimized())
            .unwrap();
        assert_eq!(trace.header(&proof).exponents(), [6, 5]);
        assert_eq!(trace.header(&proof).final_pc(), oracle.pc());
        trace.verify(&proof).unwrap();
    }
}

// keep: (e) padded RAM must contain both words of a discarded load or an unchanged store
#[test]
fn straddle_at_k_minus_2_is_accepted_and_at_k_minus_1_rejected() {
    const LOG_RAM: u8 = 10;
    const K: usize = 1 << LOG_RAM;
    let memory = memory(8);
    let io_bytes = (memory.max_input_size + memory.max_output_size + 8).next_power_of_two();
    for mode in MODES {
        for access in [asm::ld as Access, |_, base, offset| {
            asm::sd(base, 0, offset)
        }] {
            for base in [K - 2, K - 1] {
                let offset = 8 * base as i32 - io_bytes as i32;
                let pages = (offset + 0x800) >> 12;
                let words = [
                    asm::auipc(2, pages),
                    asm::addi(2, 2, offset - (pages << 12)),
                    access(0, 2, 7),
                    asm::jolt_success(),
                ];
                let trace = TestedTrace::single(&words, ZICCLSM, mode, memory, &[]);
                assert_eq!(trace.execution.facts[2].ram_word_index, base as u64);
                let witness = trace.witness_at(LOG_RAM);
                if base == K - 1 {
                    assert!(matches!(
                        witness,
                        Err(BinaryJoltProverError::RamPort(RamPortError::Address {
                            address: K,
                            words: K
                        }))
                    ));
                } else {
                    let proof = prove(
                        &trace.preprocessing,
                        &trace.statement,
                        &witness.unwrap(),
                        &BinaryJoltBackend::optimized(),
                    )
                    .unwrap();
                    assert_eq!(trace.header(&proof).log_K_ram(), LOG_RAM);
                    trace.verify(&proof).unwrap();
                }
            }
        }
    }
}

// keep: (a) the chunk boundary has the same 32 architectural registers on both sides
#[test]
fn continuation_vectors_have_32_words_with_x0_zero() {
    let mut words = vec![asm::addi(0, 0, 1); 16];
    words[0] = asm::addi(31, 0, -1);
    words.push(asm::jolt_success());
    for mode in MODES {
        let trace = TestedTrace::under(
            &words,
            ZICCLSM,
            mode,
            memory(8),
            &[],
            &Admission::chunk_fixture::<TransparentBits>(ZICCLSM, mode),
        );
        let chunks = chunk_execution(
            &trace.preprocessing,
            &trace.statement,
            TraceExponent::literal::<3>(),
            &trace.execution.facts[..trace.execution.source_rows],
            None,
            &(),
        )
        .unwrap();
        let [first, last] = <&[_; 2]>::try_from(chunks.chunks.as_slice()).unwrap();
        let after_first = first
            .statement
            .continuation
            .as_ref()
            .unwrap()
            .r_out()
            .unwrap();
        let before_last = last
            .statement
            .continuation
            .as_ref()
            .unwrap()
            .r_in()
            .unwrap();
        let mut expected = [0; 32];
        expected[31] = u64::MAX;
        assert_eq!(after_first, expected);
        assert_eq!(before_last, expected);
        for chunk in [first, last] {
            let proof = prove(
                &trace.preprocessing,
                &chunk.statement,
                &chunk.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            let _receipt = verify(VerifyRequest::chunk_bytes(
                trace.preprocessing.verifier(),
                &chunk.statement,
                &proof,
                Chunk::default(),
            ))
            .unwrap();
        }
    }
}

// keep: (a) the same offset straddles for LW but not LH, and a load-only proof needs no port increment
#[test]
fn straddle_load_at_six_without_a_store_port() {
    let words = [
        asm::auipc(9, 1),
        asm::addi(3, 0, -1),
        asm::sd(9, 3, 8),
        asm::lh(1, 9, 6),
        asm::lw(9, 9, 6),
        asm::jolt_success(),
    ];
    let trace = TestedTrace::single(&words, ZICCLSM, MODES[0], memory(8), &[]);
    assert_eq!(trace.execution.straddles.len(), 1);
    let load = &trace.execution.straddles[0];
    assert_eq!((load.pair.kind, load.pair.offset), (AccessKind::LW, 6));
    let witness = trace.witness();
    assert_eq!(witness.final_registers()[1], 0);
    assert_eq!(witness.final_registers()[9], 0xffff_ffff_ffff_0000);
    let proof = trace
        .prove_on(&witness, &BinaryJoltBackend::optimized())
        .unwrap();
    let header = trace.header(&proof);
    assert_eq!(header.records().iter().len(), 1);
    assert_eq!(
        header
            .records()
            .get(RecordType::straddle(load.pair).unwrap())
            .unwrap()
            .count(),
        Some(1)
    );
    trace.verify(&proof).unwrap();
}

// keep: (b) writing across two zero words requires both committed increments
#[test]
fn straddle_store_to_zero_words() {
    let words = [
        asm::auipc(9, 1),
        asm::addi(3, 0, -1),
        asm::sw(9, 3, 6),
        asm::jolt_success(),
    ];
    let trace = TestedTrace::single(&words, ZICCLSM, MODES[0], memory(8), &[]);
    assert_eq!(trace.execution.straddles.len(), 1);
    let store = &trace.execution.straddles[0];
    assert_eq!(store.words.pre_words, [0, 0]);
    assert_eq!(
        store.words.xor_deltas.as_deref().unwrap(),
        [0xffff_0000_0000_0000, 0xffff]
    );
    let proof = trace.prove().unwrap();
    trace.verify(&proof).unwrap();
}
