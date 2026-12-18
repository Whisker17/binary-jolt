#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

mod support;

use binary_jolt_arith::TraceExponent;
use binary_jolt_arith::{
    Addon, BaseWords, BitsBuilder, Bytecode, Configuration, CycleFacts, LaneWitness, Layout,
    LayoutError, Mode, Variant,
};
use binary_jolt_isa::{
    decode_elf_with_mode, decode_instruction as decode_binary_instruction, DecodeMode,
    SourceExecutionError, SourceTraceError, Stride, INSTRUCTION_BYTES,
};
use binary_jolt_trace::{
    adapt, preprocess, preprocess_with_configuration, trace_adapt, trace_adapt_into, AdapterError,
    FactEmissionError, IncrementalError,
};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::{error::BinaryJoltVerifierError, statement::CheckedInputs};
use common::jolt_device::MemoryLayout;
use jolt_program::{
    execution::{JoltProgram, TraceError, TraceInputs},
    image::decode::decode_instruction,
    ProgramError,
};
use jolt_riscv::{RamAccess, RamRead, RegisterState, SourceInstructionKind as Kind, RV64I};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::convert::Infallible;
use support::{address, asm, replace, Fixture, DATA, ENTRY};

const INPUT_WORD: u64 = 0xf8e7_d6c5_b4a3_9281;

type MemoryInstruction = fn(u8, u8, i32) -> u32;

#[test]
fn zero_destination_shifts_keep_normalized_source_reads() {
    let run = Fixture::new(vec![
        asm::addi(5, 0, 64),
        asm::addi(6, 0, 2),
        asm::sll(0, 5, 6),
        asm::slli(0, 5, 3),
        asm::srli(0, 5, 1),
        asm::srai(0, 5, 1),
        asm::jolt_success(),
    ])
    .complete();
    assert_eq!(run.execution.facts[2].rs1_value, 2);
    assert_eq!(run.execution.facts[2].rs2_value, 64);
    for fact in &run.execution.facts[3..6] {
        assert_eq!(
            (fact.rs1_value, fact.rs2_value, fact.rd_post_value),
            (0, 64, 0)
        );
    }
}

#[test]
fn alu_alias_loop_crosses_power_of_two_lengths() {
    for count in [31, 32, 33] {
        let mut words = vec![
            asm::addi(5, 0, 3),
            asm::addi(2, 0, 1),
            asm::add(3, 2, 2),
            asm::add(3, 3, 2),
            asm::add(2, 3, 2),
            asm::add(2, 2, 2),
            asm::addi(5, 5, -1),
            asm::bne(5, 0, -20),
        ];
        words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), count - 20));
        let halt = ENTRY + 4 * words.len() as u64;
        words.push(asm::jolt_success());
        let run = Fixture::new(words).complete();
        assert_eq!(run.prepared.output.trace.as_slice().len(), count);
        assert_eq!(run.execution.facts.len(), count.next_power_of_two());
        assert_eq!(run.execution.final_pc(), halt);
        let stall = CycleFacts {
            bytecode_index: count as u32 - 12,
            next_pc: halt,
            ..CycleFacts::default()
        };
        assert!(run.execution.facts[count..]
            .iter()
            .all(|fact| *fact == stall));
    }
}

#[test]
fn loads_and_stores_cover_every_width_and_aligned_offset() {
    let mut words = Vec::new();
    address(&mut words, 5, DATA);
    address(&mut words, 6, ENTRY - 32);
    words.extend([asm::ld(7, 6, 0), asm::sd(5, 7, 0)]);
    let loads: [(MemoryInstruction, usize); 7] = [
        (asm::lb, 1),
        (asm::lbu, 1),
        (asm::lh, 2),
        (asm::lhu, 2),
        (asm::lw, 4),
        (asm::lwu, 4),
        (asm::ld, 8),
    ];
    for (load, width) in loads {
        for offset in (0..8).step_by(width) {
            words.push(load(8, 5, offset));
        }
        words.push(load(0, 5, 0));
    }
    for (store, width) in [
        (asm::sb as MemoryInstruction, 1),
        (asm::sh, 2),
        (asm::sw, 4),
        (asm::sd, 8),
    ] {
        for offset in (0..8).step_by(width) {
            words.push(store(5, 7, offset));
        }
    }
    words.push(asm::jolt_success());
    let mut fixture = Fixture::new(words);
    fixture.inputs = INPUT_WORD.to_le_bytes().to_vec();
    let _ = fixture.complete();
}

#[test]
fn calls_save_and_restore_a_stack_frame() {
    let mut words = vec![0; 4];
    words.extend([
        asm::addi(3, 0, 5),
        asm::jal(1, 8),
        asm::jolt_success(),
        asm::addi(2, 2, -16),
        asm::sd(2, 1, 8),
        asm::sd(2, 3, 0),
        asm::addi(3, 3, 1),
        asm::ld(1, 2, 8),
        asm::ld(3, 2, 0),
        asm::addi(2, 2, 16),
        asm::jalr(0, 1, 0),
    ]);
    let fixture = Fixture::new(words.clone());
    let program = preprocess(&fixture.elf(), fixture.config, DecodeMode::Strict).unwrap();
    let layout = MemoryLayout::try_new(&program.memory_config).unwrap();
    let mut prologue = Vec::new();
    address(
        &mut prologue,
        2,
        (layout.stack_end + layout.stack_size) & !15,
    );
    words[..4].copy_from_slice(&prologue);
    let _ = Fixture::new(words).complete();
}

#[test]
fn input_output_and_termination_agree_with_public_memory() {
    let mut words = Vec::new();
    address(&mut words, 5, ENTRY - 32);
    address(&mut words, 6, ENTRY - 24);
    address(&mut words, 7, ENTRY - 8);
    words.extend([
        asm::ld(8, 5, 0),
        asm::sd(6, 8, 0),
        asm::addi(9, 0, 1),
        asm::sd(7, 9, 0),
        asm::addi(0, 0, 0),
        asm::jolt_success(),
    ]);
    let mut fixture = Fixture::new(words);
    fixture.inputs = INPUT_WORD.to_le_bytes().to_vec();
    let run = fixture.complete();
    let statement = run.prepared.statement();
    let checked = CheckedInputs::of_statement(
        run.prepared.preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(run.execution.log_T())).unwrap(),
        run.execution.log_K_ram,
        run.execution.final_pc(),
    )
    .unwrap();
    run.witness.check_outputs(&checked).unwrap();
    assert_eq!(run.prepared.output.device.outputs, INPUT_WORD.to_le_bytes());
    assert_eq!(run.witness.layout().lowest_address(), ENTRY - 32);
    assert!(run.execution.facts.len() > run.prepared.output.trace.as_slice().len());
    for (cycle, facts) in run.execution.facts.iter().enumerate() {
        let words = run.witness.cycle_words(cycle).unwrap();
        let row = &run.witness.bytecode().rows()[facts.bytecode_index as usize];
        if row.variant.unwrap().access().is_none() {
            assert_eq!(
                (
                    facts.ram_word_index,
                    facts.ram_pre_value,
                    facts.ram_post_value
                ),
                (0, 0, 0)
            );
            assert_eq!(words.ram_read_value, INPUT_WORD);
        }
    }
}

#[test]
fn source_list_identity_maps_to_dense_indices_over_omitted_words() {
    for (omitted, mode) in [
        (0, DecodeMode::Strict),
        (0x0220_81b3, DecodeMode::DataHoles),
    ] {
        let mut fixture = Fixture::new(vec![
            asm::jal(0, 8),
            omitted,
            asm::addi(3, 0, 1),
            asm::addi(4, 0, 2),
            asm::jolt_success(),
        ]);
        fixture.mode = mode;
        let run = fixture.complete();
        assert_eq!(
            run.prepared
                .preprocessing
                .statics()
                .bytecode
                .bytecode()
                .log_K(),
            3
        );
        let second = run.prepared.output.trace.as_slice()[1];
        assert_eq!(second.instruction_index(), 1);
        assert_eq!(Stride::FULL.slots(second.pc() - ENTRY), 2);
        assert_eq!(run.execution.facts[1].bytecode_index, 2);
    }
}

#[test]
fn operand_presence_matches_all_fifty_traced_kinds_and_x0_destinations() {
    let corpus = [
        (Kind::LUI, asm::lui(3, 1)),
        (Kind::AUIPC, asm::auipc(3, 1)),
        (Kind::JAL, asm::jal(3, 4)),
        (Kind::JALR, asm::jalr(3, 1, 4)),
        (Kind::BEQ, asm::beq(1, 2, 4)),
        (Kind::BNE, asm::bne(1, 2, 4)),
        (Kind::BLT, asm::blt(1, 2, 4)),
        (Kind::BGE, asm::bge(1, 2, 4)),
        (Kind::BLTU, asm::bltu(1, 2, 4)),
        (Kind::BGEU, asm::bgeu(1, 2, 4)),
        (Kind::LB, asm::lb(3, 1, 0)),
        (Kind::LH, asm::lh(3, 1, 0)),
        (Kind::LW, asm::lw(3, 1, 0)),
        (Kind::LD, asm::ld(3, 1, 0)),
        (Kind::LBU, asm::lbu(3, 1, 0)),
        (Kind::LHU, asm::lhu(3, 1, 0)),
        (Kind::LWU, asm::lwu(3, 1, 0)),
        (Kind::SB, asm::sb(1, 2, 0)),
        (Kind::SH, asm::sh(1, 2, 0)),
        (Kind::SW, asm::sw(1, 2, 0)),
        (Kind::SD, asm::sd(1, 2, 0)),
        (Kind::ADDI, asm::addi(3, 1, 1)),
        (Kind::SLTI, asm::slti(3, 1, 1)),
        (Kind::SLTIU, asm::sltiu(3, 1, 1)),
        (Kind::XORI, asm::xori(3, 1, 1)),
        (Kind::ORI, asm::ori(3, 1, 1)),
        (Kind::ANDI, asm::andi(3, 1, 1)),
        (Kind::SLLI, asm::slli(3, 1, 1)),
        (Kind::SRLI, asm::srli(3, 1, 1)),
        (Kind::SRAI, asm::srai(3, 1, 1)),
        (Kind::ADD, asm::add(3, 1, 2)),
        (Kind::SUB, asm::sub(3, 1, 2)),
        (Kind::SLL, asm::sll(3, 1, 2)),
        (Kind::SLT, asm::slt(3, 1, 2)),
        (Kind::SLTU, asm::sltu(3, 1, 2)),
        (Kind::XOR, asm::xor(3, 1, 2)),
        (Kind::SRL, asm::srl(3, 1, 2)),
        (Kind::SRA, asm::sra(3, 1, 2)),
        (Kind::OR, asm::or(3, 1, 2)),
        (Kind::AND, asm::and(3, 1, 2)),
        (Kind::ADDIW, asm::addiw(3, 1, 1)),
        (Kind::SLLIW, asm::slliw(3, 1, 1)),
        (Kind::SRLIW, asm::srliw(3, 1, 1)),
        (Kind::SRAIW, asm::sraiw(3, 1, 1)),
        (Kind::ADDW, asm::addw(3, 1, 2)),
        (Kind::SUBW, asm::subw(3, 1, 2)),
        (Kind::SLLW, asm::sllw(3, 1, 2)),
        (Kind::SRLW, asm::srlw(3, 1, 2)),
        (Kind::SRAW, asm::sraw(3, 1, 2)),
        (Kind::FENCE, asm::fence(15, 15)),
    ];
    assert_eq!(corpus.len(), 50);
    // Jumps and loads to x0 decode to their no-write variants.
    let x0_destinations = [
        (Kind::JAL, asm::jal(0, 4)),
        (Kind::JALR, asm::jalr(0, 1, 4)),
        (Kind::LB, asm::lb(0, 1, 0)),
        (Kind::LBU, asm::lbu(0, 1, 0)),
        (Kind::LH, asm::lh(0, 1, 0)),
        (Kind::LHU, asm::lhu(0, 1, 0)),
        (Kind::LW, asm::lw(0, 1, 0)),
        (Kind::LWU, asm::lwu(0, 1, 0)),
        (Kind::LD, asm::ld(0, 1, 0)),
    ];
    let source: Vec<_> = corpus
        .iter()
        .chain(&x0_destinations)
        .enumerate()
        .map(|(index, &(kind, word))| {
            let source =
                decode_instruction(word, ENTRY + index as u64 * INSTRUCTION_BYTES, false, RV64I)
                    .unwrap();
            assert_eq!(source.kind(), kind);
            source
        })
        .collect();
    let bytecode = Bytecode::preprocess(&source, &Layout::new(6, 5, ENTRY - 32).unwrap()).unwrap();
    for (instruction, row) in source.iter().zip(bytecode.rows()) {
        let operands = instruction.row().operands;
        let a = operands.rs1.unwrap_or(0);
        let b = operands.rs2.unwrap_or(0);
        let d = operands.rd.unwrap_or(0);
        let expected = match instruction.kind() {
            Kind::LB | Kind::LBU | Kind::LH | Kind::LHU | Kind::LW | Kind::LWU | Kind::LD => {
                (0, a, d)
            }
            Kind::SB | Kind::SH | Kind::SW | Kind::SD => (0, a, b),
            Kind::SLL
            | Kind::SRL
            | Kind::SRA
            | Kind::SLLW
            | Kind::SRLW
            | Kind::SRAW
            | Kind::SLLI
            | Kind::SRLI
            | Kind::SRAI
            | Kind::SLLIW
            | Kind::SRLIW
            | Kind::SRAIW
            | Kind::JALR => (b, a, d),
            _ => (a, b, d),
        };
        assert_eq!((row.rs1, row.rs2, row.rd), expected);
        let ports = match instruction.kind() {
            Kind::LB
            | Kind::LBU
            | Kind::LH
            | Kind::LHU
            | Kind::LW
            | Kind::LWU
            | Kind::LD
            | Kind::SB
            | Kind::SH
            | Kind::SW
            | Kind::SD
            | Kind::JALR => (false, true, true),
            Kind::JAL | Kind::AUIPC => (false, false, true),
            Kind::BEQ | Kind::BNE | Kind::BLT | Kind::BGE | Kind::BLTU | Kind::BGEU => {
                (true, true, false)
            }
            Kind::ECALL | Kind::EBREAK => (false, false, false),
            _ => (true, true, true),
        };
        let named = row.variant.unwrap().operands();
        assert_eq!((named.rs1, named.rs2, named.rd), ports);
        assert_eq!(
            row.variant.unwrap().access().is_some(),
            matches!(
                instruction.kind(),
                Kind::LB
                    | Kind::LBU
                    | Kind::LH
                    | Kind::LHU
                    | Kind::LW
                    | Kind::LWU
                    | Kind::LD
                    | Kind::SB
                    | Kind::SH
                    | Kind::SW
                    | Kind::SD
            )
        );
    }
    let uncovered: Vec<_> = Configuration::default()
        .variants()
        .filter(|&variant| {
            !bytecode
                .rows()
                .iter()
                .any(|row| row.variant == Some(variant))
        })
        .collect();
    assert_eq!(
        uncovered,
        [Variant::ECALL, Variant::EBREAK, Variant::SUCCESS]
    );
}

#[test]
fn ram_exponent_boundaries_are_candidates_for_the_statement_checker() {
    use binary_jolt_prover::commitment::transparent::TransparentBits;
    use binary_jolt_verifier::{
        admission::Admission, preprocessing::VerifierPreprocessing, program::ProgramMode,
    };
    use std::sync::Arc;

    let mut words = Vec::new();
    address(&mut words, 5, DATA);
    words.extend([asm::ld(1, 5, 0), asm::jolt_success()]);
    let prepared = Fixture::new(words).prepare();
    let lowest = prepared
        .preprocessing
        .statics()
        .bytecode
        .bytecode()
        .lowest_address();
    let mut rows = prepared.output.trace.as_slice().to_vec();
    let base = rows[4];
    for (index, expected) in [(31, 5), (32, 6), (63, 6), (64, 7)] {
        rows[4] = replace(
            base,
            base.instruction_index(),
            base.registers(),
            RamAccess::Read(RamRead {
                address: lowest + index * 8,
                value: 0,
            }),
        );
        assert_eq!(prepared.adapt(&rows).unwrap().log_K_ram, expected);
    }
    rows[4] = replace(
        base,
        base.instruction_index(),
        base.registers(),
        RamAccess::Read(RamRead {
            address: lowest + (1 << 32) * 8,
            value: 0,
        }),
    );
    assert!(matches!(
        prepared.adapt(&rows),
        Err(AdapterError::Layout(LayoutError::RamExponentTooLarge {
            log_K_ram: 33
        }))
    ));
    for b in 1..=Configuration::RV64I.max_log_bytecode() {
        assert!(matches!(
            Layout::new(b, 33, lowest),
            Err(LayoutError::RamExponentTooLarge { log_K_ram: 33 })
        ));
    }
    rows[4] = replace(
        base,
        base.instruction_index(),
        base.registers(),
        RamAccess::Read(RamRead {
            address: lowest + (1 << 20) * 8,
            value: 0,
        }),
    );
    let execution = prepared.adapt(&rows).unwrap();
    let statement = prepared.statement();
    let admission = Admission::fixture_with_ram::<TransparentBits>(
        Configuration::RV64I,
        ProgramMode::Public,
        execution.log_K_ram,
    );
    let verifier = VerifierPreprocessing::<TransparentBits>::public(
        Arc::clone(prepared.preprocessing.program().public().unwrap()),
        (),
        &admission,
    )
    .with_descriptor(admission.selected_row().digest())
    .unwrap();
    assert!(matches!(
        CheckedInputs::of_statement(
            &verifier,
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
            execution.log_K_ram,
            execution.final_pc()
        ),
        Err(BinaryJoltVerifierError::RamTooLarge)
    ));
}

#[test]
fn parallel_chunks_preserve_facts_maximum_and_first_error() {
    let mut words = Vec::new();
    address(&mut words, 5, DATA);
    words.extend([
        asm::lui(6, 12),
        asm::ld(7, 5, 0),
        asm::addi(6, 6, -1),
        asm::bne(6, 0, -8),
        asm::jolt_success(),
    ]);
    let prepared = Fixture::new(words).prepare();
    let mut rows = prepared.output.trace.as_slice().to_vec();
    assert!(rows.len() > 1 << 17);
    let pools: Vec<_> = [1, 8]
        .into_iter()
        .map(|threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect();
    let loads: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(cycle, row)| matches!(row.ram_access(), RamAccess::Read(_)).then_some(cycle))
        .collect();
    let earlier = *loads.iter().find(|&&cycle| cycle > 100).unwrap();
    let later = *loads
        .iter()
        .find(|&&cycle| cycle > (1 << 16) + 100)
        .unwrap();
    let lowest = prepared
        .preprocessing
        .statics()
        .bytecode
        .bytecode()
        .lowest_address();
    for cycle in [earlier, later] {
        let old = rows[cycle];
        rows[cycle] = replace(
            old,
            old.instruction_index(),
            old.registers(),
            RamAccess::Read(RamRead {
                address: lowest + 8 * (1 << 15),
                value: 0,
            }),
        );
        let one = pools[0].install(|| prepared.adapt(&rows)).unwrap();
        let eight = pools[1].install(|| prepared.adapt(&rows)).unwrap();
        assert_eq!(one.facts, eight.facts);
        assert_eq!(one.log_K_ram, eight.log_K_ram);
        assert_eq!(one.log_K_ram, 16);
        rows[cycle] = old;
    }
    let old = rows[earlier];
    rows[earlier] = replace(
        old,
        old.instruction_index(),
        old.registers(),
        RamAccess::Read(RamRead {
            address: lowest - 8,
            value: 0,
        }),
    );
    let old = rows[later];
    rows[later] = replace(old, u32::MAX, RegisterState::default(), old.ram_access());
    for pool in pools {
        assert!(matches!(pool.install(|| prepared.adapt(&rows)),
            Err(AdapterError::AddressBelowRam { cycle, address })
                if cycle == earlier && address == lowest - 8));
    }
    assert!(matches!(
        adapt(
            prepared.preprocessing.statics().bytecode.bytecode(),
            &prepared.preprocessing.image(),
            &prepared.output.device.memory_layout,
            ENTRY + 4,
            &rows,
            &[]
        ),
        Err(AdapterError::EntryPc { cycle: 0, .. })
    ));
}

#[test]
fn parallel_collection_preserves_literal_execution_facts() {
    let words = vec![
        asm::addi(3, 0, 7),
        asm::addi(3, 3, -2),
        asm::add(4, 3, 3),
        asm::lui(6, 16),
        asm::addi(6, 6, -1),
        asm::bne(6, 0, -4),
        asm::jolt_success(),
    ];
    let prepared = Fixture::new(words).prepare();
    let rows = prepared.output.trace.as_slice();
    assert_eq!(rows.len(), 4 + (1 << 17));
    let halt_pc = ENTRY + 24;
    let expected = [
        CycleFacts {
            bytecode_index: 0,
            rd_post_value: 7,
            next_pc: ENTRY + 4,
            ..CycleFacts::default()
        },
        CycleFacts {
            bytecode_index: 1,
            rs1_value: 7,
            rd_pre_value: 7,
            rd_post_value: 5,
            next_pc: ENTRY + 8,
            ..CycleFacts::default()
        },
        CycleFacts {
            bytecode_index: 2,
            rs1_value: 5,
            rs2_value: 5,
            rd_post_value: 10,
            next_pc: ENTRY + 12,
            ..CycleFacts::default()
        },
        CycleFacts {
            bytecode_index: 6,
            next_pc: halt_pc,
            ..CycleFacts::default()
        },
    ];
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let execution = pool.install(|| prepared.adapt(rows)).unwrap();
        assert_eq!(execution.facts.len(), 1 << 18);
        assert_eq!(&execution.facts[..3], &expected[..3]);
        assert!(execution.facts[rows.len()..]
            .iter()
            .all(|fact| *fact == expected[3]));
        assert_eq!(execution.final_pc(), halt_pc);
    }
}

/// A load loop of more than two `2^18`-row tracer chunks, followed by `tail`.
fn chunked_loop(tail: &[u32]) -> Vec<u32> {
    let mut words = Vec::new();
    address(&mut words, 5, DATA);
    words.extend([
        asm::lui(6, 48),
        asm::ld(7, 5, 0),
        asm::addi(6, 6, -1),
        asm::bne(6, 0, -8),
    ]);
    words.extend(tail);
    words
}

fn pools() -> Vec<ThreadPool> {
    [1, 4]
        .into_iter()
        .map(|threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect()
}

#[test]
fn chunked_adaptation_matches_contiguous_on_every_pool() {
    let prepared = Fixture::new(chunked_loop(&[asm::jolt_success()])).prepare();
    let rows = prepared.output.trace.as_slice();
    assert!(rows.len() > 2 << 18);
    let contiguous = prepared.adapt(rows).unwrap();
    let stall = CycleFacts {
        bytecode_index: 8,
        next_pc: ENTRY + 32,
        ..CycleFacts::default()
    };
    assert_eq!(contiguous.facts.len(), 1 << 20);
    assert_eq!(contiguous.final_pc(), ENTRY + 32);
    assert!(contiguous.facts[rows.len()..]
        .iter()
        .all(|fact| *fact == stall));
    let lowest = prepared
        .preprocessing
        .statics()
        .bytecode
        .bytecode()
        .lowest_address();
    assert_eq!(contiguous.facts[5].ram_word_index, (DATA - lowest) / 8);
    for pool in pools() {
        let chunked = pool
            .install(|| prepared.trace_adapt(prepared.preprocessing.program().metadata().entry_pc))
            .unwrap();
        assert_eq!(chunked.trace.facts, contiguous.facts);
        assert_eq!(chunked.trace.log_K_ram, contiguous.log_K_ram);
        assert_eq!(chunked.dimensions, prepared.output.dimensions);
        assert_eq!(chunked.device, prepared.output.device);
    }
}

#[test]
fn tracing_checks_profile_admission_and_memory_before_reading_the_elf() {
    let fixture = Fixture::new(vec![asm::jolt_success()]);
    let instruction = decode_binary_instruction(
        asm::jolt_success(),
        ENTRY,
        false,
        &Configuration::RV64I.source_profile(),
    )
    .unwrap();
    for configuration in Configuration::ALL {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode = Bytecode::preprocess(std::slice::from_ref(&instruction), &layout).unwrap();
        for program_size in [None, Some(8)] {
            let mut memory = fixture.config;
            memory.program_size = program_size;
            let traced = trace_adapt(
                b"invalid ELF",
                &[],
                &memory,
                fixture.mode,
                &bytecode,
                &[],
                ENTRY,
            );
            if program_size.is_none() {
                assert!(matches!(traced, Err(AdapterError::MemoryLayout(_))));
            } else {
                assert!(matches!(
                    traced,
                    Err(AdapterError::Trace(SourceExecutionError::Trace(
                        TraceError::Program(ProgramError::MalformedImage(_))
                    )))
                ));
            }
            let incremental = trace_adapt_into(
                b"invalid ELF",
                &[],
                &memory,
                fixture.mode,
                &bytecode,
                &[],
                ENTRY,
                |_| Ok::<_, FactEmissionError<Infallible>>(()),
            );
            if configuration.xkeccak() {
                assert!(matches!(incremental,
                    Err(IncrementalError::Adapter(AdapterError::Configuration { configuration: found })) if found == configuration));
            } else if program_size.is_none() {
                assert!(matches!(
                    incremental,
                    Err(IncrementalError::Adapter(AdapterError::MemoryLayout(_)))
                ));
            } else {
                assert!(matches!(
                    incremental,
                    Err(IncrementalError::Adapter(AdapterError::Trace(
                        SourceExecutionError::Trace(TraceError::Program(
                            ProgramError::MalformedImage(_)
                        ))
                    )))
                ));
            }
        }
    }
}

#[test]
fn every_configuration_admits_jolt_success_and_no_other_jolt_custom_word() {
    let word = asm::jolt_success();
    assert!(matches!(
        decode_instruction(word, ENTRY, false, RV64I),
        Err(ProgramError::IllegalSourceInstruction(Kind::JoltSuccess))
    ));
    assert!(!RV64I.supports_source(Kind::JoltSuccess));
    assert!(RV64I.source_dense_index(Kind::JoltSuccess).is_none());

    let host_io = (0x123 << 20) | (10 << 15) | (0b010 << 12) | 0x5b;
    for configuration in Configuration::ALL {
        let profile = configuration.source_profile();
        assert!(profile.supports_source(Kind::JoltSuccess));
        assert!(profile.source_dense_index(Kind::JoltSuccess).is_some());
        let success = Fixture::new(vec![asm::addi(5, 0, 1), asm::jolt_success()]);
        let program = preprocess_with_configuration(
            &success.elf(),
            success.config,
            success.mode,
            configuration,
        )
        .unwrap();
        let halt = program.bytecode.index_of_pc(ENTRY + 4).unwrap();
        assert_eq!(
            program.bytecode.rows()[halt].variant,
            Some(Variant::SUCCESS),
            "{configuration}"
        );
        let custom = Fixture::new(vec![host_io, asm::jolt_success()]);
        assert!(
            matches!(
                preprocess_with_configuration(
                    &custom.elf(),
                    custom.config,
                    custom.mode,
                    configuration
                ),
                Err(AdapterError::Program(
                    ProgramError::IllegalSourceInstruction(Kind::VirtualHostIO(_))
                ))
            ),
            "{configuration}"
        );
    }
}

/// An RV64M R-type word: `funct7 = 1`, major opcode OP (`0x33`) or OP-32 (`0x3b`).
fn rv64m(major: u32, funct3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    1 << 25
        | u32::from(rs2) << 20
        | u32::from(rs1) << 15
        | funct3 << 12
        | u32::from(rd) << 7
        | major
}

#[test]
fn rv64m_instructions_adapt_under_rv64im_as_advice_rows_with_their_results() {
    // Each RV64M destination with its RISC-V M result: x5 = -7, x6 = 3,
    // x14 = -2^63, x15 = -1 and x18 = -2^31.
    let expected = [
        (rv64m(0x33, 0, 7, 5, 6), 7, (-21_i64) as u64),  // MUL
        (rv64m(0x33, 1, 8, 5, 6), 8, u64::MAX),          // MULH: high word of -21
        (rv64m(0x33, 4, 9, 5, 6), 9, (-2_i64) as u64),   // DIV rounds toward zero
        (rv64m(0x3b, 6, 10, 5, 6), 10, u64::MAX),        // REMW: -7 rem 3 = -1
        (rv64m(0x33, 4, 11, 5, 0), 11, u64::MAX),        // DIV by zero
        (rv64m(0x3b, 6, 12, 5, 0), 12, (-7_i64) as u64), // REMW by zero: the dividend
        (rv64m(0x33, 5, 13, 5, 6), 13, 0x5555_5555_5555_5553), // DIVU (2^64 - 7) / 3
        (rv64m(0x33, 4, 16, 14, 15), 16, 1 << 63),       // DIV overflow: the dividend
        (rv64m(0x33, 6, 17, 14, 15), 17, 0),             // REM overflow
        (rv64m(0x3b, 4, 19, 18, 15), 19, 0xffff_ffff_8000_0000), // DIVW overflow
        (rv64m(0x3b, 0, 20, 14, 15), 20, 0),             // MULW of the low words
    ];
    let mut words = vec![
        asm::addi(5, 0, -7),
        asm::addi(6, 0, 3),
        asm::addi(14, 0, -1),
        asm::slli(14, 14, 63),
        asm::addi(15, 0, -1),
        asm::lui(18, -(1 << 19)),
    ];
    words.extend(expected.iter().map(|&(word, _, _)| word));
    let noop = ENTRY + 4 * words.len() as u64;
    words.push(rv64m(0x33, 0, 0, 5, 6)); // MUL x0: the NOOP row
    words.push(asm::jolt_success());
    let fixture = Fixture::new(words);
    let elf = fixture.elf();
    for configuration in [
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::Zicclsm),
    ] {
        assert!(matches!(
            preprocess_with_configuration(&elf, fixture.config, fixture.mode, configuration),
            Err(AdapterError::Program(
                ProgramError::IllegalSourceInstruction(Kind::MUL)
            ))
        ));
    }
    let rv64im = Configuration::RV64I.with(Addon::M);
    let program =
        preprocess_with_configuration(&elf, fixture.config, fixture.mode, rv64im).unwrap();
    let bytecode = &program.bytecode;
    let execution = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        fixture.mode,
        bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap()
    .trace;
    let mut incremental = Vec::new();
    let summary = trace_adapt_into(
        &elf,
        &[],
        &program.memory_config,
        fixture.mode,
        bytecode,
        &program.image,
        program.entry_pc,
        |fact| {
            incremental.push(fact);
            Ok::<_, FactEmissionError<Infallible>>(())
        },
    )
    .unwrap()
    .trace;
    assert_eq!(incremental, execution.facts);
    assert_eq!(summary.log_K_ram, execution.log_K_ram);
    let layout = Layout::new_with_configuration(
        bytecode.log_K(),
        usize::from(execution.log_K_ram),
        bytecode.lowest_address(),
        rv64im,
    )
    .unwrap();
    let builder = BitsBuilder::new(&layout, bytecode).unwrap();
    let mut advice = Vec::new();
    for fact in &execution.facts {
        let row = &bytecode.rows()[fact.bytecode_index as usize];
        let bits = builder.bits_row(fact).unwrap();
        let witness = LaneWitness::compute(&layout, row, &BaseWords::from_facts(fact), &bits);
        assert!(witness.lane_values().check().is_ok(), "{:#x}", row.pc);
        if row.variant == Some(Variant::ADVICE) {
            assert_eq!(row.mode, Mode::for_source(bytecode_kind(&elf, row.pc)));
            advice.push((row.rd, fact.rd_post_value));
        }
        if row.pc == noop {
            assert_eq!(row.variant, Some(Variant::NOOP));
            assert_eq!((row.mode, fact.rd_post_value), (None, 0));
        }
    }
    assert_eq!(
        advice,
        expected
            .iter()
            .map(|&(_, rd, value)| (rd, value))
            .collect::<Vec<_>>()
    );
}

#[test]
fn source_tracer_decodes_rv64m_only_when_given_the_rv64im_profile() {
    let mul = ENTRY + 8;
    let fixture = Fixture::new(vec![
        asm::addi(5, 0, 6),
        asm::addi(6, 0, 7),
        rv64m(0x33, 0, 7, 5, 6),
        asm::jolt_success(),
    ]);
    let elf = fixture.elf();
    let rv64im = Configuration::RV64I.with(Addon::M);
    let memory_config = preprocess_with_configuration(&elf, fixture.config, fixture.mode, rv64im)
        .unwrap()
        .memory_config;
    let profile = rv64im.source_profile();
    let program = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let inputs = || TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory_config);
    assert!(matches!(
        SourceTracerBackend::default().trace(&program, inputs()),
        Err(SourceExecutionError::Trace(TraceError::Program(
            ProgramError::IllegalSourceInstruction(Kind::MUL)
        )))
    ));
    let rows = SourceTracerBackend::default()
        .with_profile(profile)
        .trace(&program, inputs())
        .unwrap()
        .trace;
    let row = rows.iter().find(|row| row.pc() == mul).unwrap();
    assert_eq!(row.rd_post_value(), 42);
}

/// The decoded kind of the RV64IM instruction at `pc`.
fn bytecode_kind(elf: &[u8], pc: u64) -> Kind {
    let profile = Configuration::RV64I.with(Addon::M).source_profile();
    let decoded = decode_elf_with_mode(elf, &profile, DecodeMode::Strict).unwrap();
    decoded
        .instructions
        .iter()
        .find(|instruction| instruction.row().address as u64 == pc)
        .unwrap()
        .kind()
}

#[test]
fn trace_errors_take_precedence_over_chunked_adaptation_errors() {
    let faulting = Fixture::new(chunked_loop(&[asm::ecall(), asm::jolt_success()]));
    let elf = faulting.elf();
    let program = preprocess(&elf, faulting.config, faulting.mode).unwrap();
    let clean = Fixture::new(chunked_loop(&[asm::jolt_success()])).prepare();
    for pool in pools() {
        for entry_pc in [ENTRY, ENTRY + 4] {
            let traced = pool.install(|| {
                trace_adapt(
                    &elf,
                    &[],
                    &program.memory_config,
                    faulting.mode,
                    &program.bytecode,
                    &program.image,
                    entry_pc,
                )
            });
            assert!(matches!(
                traced,
                Err(AdapterError::Trace(SourceExecutionError::Source(
                    SourceTraceError::UnsupportedInstruction { pc, kind: Kind::ECALL }
                ))) if pc == ENTRY + 32
            ));
        }
        assert!(matches!(
            pool.install(|| clean.trace_adapt(ENTRY + 4)),
            Err(AdapterError::EntryPc { cycle: 0, pc: ENTRY, entry_pc }) if entry_pc == ENTRY + 4
        ));
    }
}

#[test]
fn chunked_adaptation_returns_the_earliest_error_of_a_later_chunk() {
    // The second bytecode omits the NOP, so its rank names the halt's PC.
    let prepared = Fixture::new(chunked_loop(&[asm::addi(0, 0, 0), asm::jolt_success()])).prepare();
    let mut holed = Fixture::new(chunked_loop(&[0, asm::jolt_success()]));
    holed.mode = DecodeMode::DataHoles;
    let other = preprocess(&holed.elf(), holed.config, holed.mode).unwrap();
    let rows = prepared.output.trace.as_slice();
    let cycle = rows.len() - 1;
    assert!(cycle > 2 << 18);
    let earliest = |result: Result<_, AdapterError>| {
        matches!(result, Err(AdapterError::InstructionIndex { cycle: found, pc, index: 8 })
            if found == cycle && pc == ENTRY + 32)
    };
    assert!(earliest(adapt(
        &other.bytecode,
        &other.image,
        &prepared.output.device.memory_layout,
        prepared.preprocessing.program().metadata().entry_pc,
        rows,
        &[]
    )));
    for pool in pools() {
        let chunked = pool.install(|| {
            trace_adapt(
                &prepared.elf,
                &[],
                &prepared.memory_config,
                prepared.mode,
                &other.bytecode,
                &other.image,
                prepared.preprocessing.program().metadata().entry_pc,
            )
            .map(|output| output.trace)
        });
        assert!(earliest(chunked));
    }
}

mod incremental;
