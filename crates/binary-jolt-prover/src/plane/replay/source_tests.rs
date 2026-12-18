use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use crate::plane::BinaryJoltWitness;
use crate::witness_fixtures::asm;
use crate::witness_fixtures::interp::{Error as InterpreterError, Machine};
use binary_jolt_arith::{Addon, Bytecode, Configuration, LaneWitness, Layout, Words};
use binary_jolt_isa::{
    decode_instruction, DecodeMode, SecondWord, SourceExecutionError, SourceTraceError,
    SourceTraceRow,
};
use binary_jolt_trace::{
    adapt, preprocess_with_configuration, trace, trace_adapt, trace_adapt_into, AdapterError,
    Execution, FactEmissionError, IncrementalError, Program,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceOutput;
use jolt_riscv::{RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite};
use rayon::ThreadPoolBuilder;
use std::convert::Infallible;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const DATA: u64 = RAM_START_ADDRESS + 0x1000;
const FIRST_ACCESS: usize = 12;
const LOG_K_RAM: u8 = 10;
const ORIGINAL: [u8; 16] = [
    0x81, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x92, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0,
];

type MemoryInstruction = fn(u8, u8, i32) -> u32;

struct Prepared {
    elf: Vec<u8>,
    words: Vec<u32>,
    memory_config: MemoryConfig,
    bytecode: Bytecode,
    image: Vec<(u64, u64)>,
    output: TraceOutput<Vec<SourceTraceRow>>,
    second_words: Vec<SecondWord>,
}

impl Prepared {
    fn new(tail: &[u32]) -> Self {
        Self::with_data(tail, 0x2000, DATA)
    }

    /// Traces `tail` after a prelude that copies `ORIGINAL` from the input to
    /// `data` and leaves `x5 = data`.
    fn with_data(tail: &[u32], heap_size: u64, data: u64) -> Self {
        let (words, elf, program) = Self::compile(tail, heap_size, data);
        let (output, second_words) =
            trace(&elf, &ORIGINAL, &program.memory_config, DecodeMode::Strict).unwrap();
        Self {
            elf,
            words,
            memory_config: program.memory_config,
            bytecode: program.bytecode,
            image: program.image,
            output,
            second_words,
        }
    }

    fn compile(tail: &[u32], heap_size: u64, data: u64) -> (Vec<u32>, Vec<u8>, Program) {
        let config = MemoryConfig {
            max_input_size: 16,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size,
            program_size: Some(0),
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let mut words = Vec::new();
        Self::address(&mut words, 5, data);
        Self::address(&mut words, 6, memory.input_start);
        words.extend([
            asm::ld(7, 6, 0),
            asm::sd(5, 7, 0),
            asm::ld(8, 6, 8),
            asm::sd(5, 8, 8),
        ]);
        assert_eq!(words.len(), FIRST_ACCESS);
        words.extend_from_slice(tail);
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = preprocess_with_configuration(
            &elf,
            config,
            DecodeMode::Strict,
            Configuration::RV64I.with(Addon::Zicclsm),
        )
        .unwrap();
        (words, elf, program)
    }

    fn address(words: &mut Vec<u32>, rd: u8, address: u64) {
        let upper = (address + 0x800) & !0xfff;
        words.extend([
            asm::lui(rd, (upper as u32 as i32) >> 12),
            asm::slli(rd, rd, 32),
            asm::srli(rd, rd, 32),
            asm::addi(rd, rd, (address as i64 - upper as i64) as i32),
        ]);
    }

    fn adapt(&self, second_words: &[SecondWord]) -> Result<Execution, AdapterError> {
        adapt(
            &self.bytecode,
            &self.image,
            &self.output.device.memory_layout,
            RAM_START_ADDRESS,
            &self.output.trace,
            second_words,
        )
    }

    fn fused(&self) -> TraceOutput<Execution> {
        trace_adapt(
            &self.elf,
            &ORIGINAL,
            &self.memory_config,
            DecodeMode::Strict,
            &self.bytecode,
            &self.image,
            RAM_START_ADDRESS,
        )
        .unwrap()
    }

    fn witness(&self, execution: &Execution) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let memory = &self.output.device.memory_layout;
        replay(
            &self.bytecode,
            execution,
            memory,
            initial_ram(&self.image, memory),
        )
    }

    fn assert_cycles(&self, execution: &Execution) {
        let rows = self.output.trace.len();
        assert_eq!(execution.source_rows, rows);
        assert_eq!(execution.facts.len(), rows.max(2).next_power_of_two());
        let halt_pc = RAM_START_ADDRESS + 4 * (self.words.len() as u64 - 1);
        let halt = self.bytecode.index_of_pc(halt_pc).unwrap();
        assert_eq!(
            execution
                .facts
                .iter()
                .position(|fact| fact.bytecode_index as usize == halt),
            (rows < execution.facts.len()).then_some(rows)
        );
    }

    fn check(&self, execution: &Execution) -> BinaryJoltWitness {
        let witness = self.witness(execution).unwrap();
        check_rows(&witness, execution);
        witness
    }

    /// Requires the interpreter, from the same program and initial RAM, to take
    /// every source step and second word, and to end with the replayed RAM.
    fn assert_matches_interpreter(&self) {
        let lowest_address = self.bytecode.lowest_address();
        let mut machine = interpreter(
            &self.words,
            lowest_address,
            LOG_K_RAM,
            &initial_ram(&self.image, &self.output.device.memory_layout),
        );
        assert_interpreter_rows(
            &mut machine,
            lowest_address,
            &self.output.trace,
            &self.second_words,
        );
        let execution = self.adapt(&self.second_words).unwrap();
        assert_eq!(execution.log_K_ram, LOG_K_RAM);
        let witness = self.check(&execution);
        assert_eq!(witness.final_ram().len(), 1 << LOG_K_RAM);
        for (index, &word) in witness.final_ram().iter().enumerate() {
            assert_eq!(
                machine.ram_word(index as u64).unwrap(),
                word,
                "word {index}"
            );
        }
    }
}

fn replay(
    bytecode: &Bytecode,
    execution: &Execution,
    memory: &MemoryLayout,
    initial_ram: Vec<(u64, u64)>,
) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
    let layout = Layout::new_with_configuration(
        bytecode.log_K(),
        usize::from(execution.log_K_ram),
        bytecode.lowest_address(),
        bytecode.configuration(),
    )
    .unwrap();
    BinaryJoltWitness::from_facts_with_ports(
        layout,
        StaticBytecode::new(bytecode.clone()).unwrap(),
        &execution.facts,
        initial_ram,
        memory,
        &execution.ports,
        &execution.straddles,
    )
}

fn check_rows(witness: &BinaryJoltWitness, execution: &Execution) {
    let layout = witness.layout();
    let mut straddles = execution.straddles.iter().peekable();
    for (cycle, bits) in witness.bits().iter().enumerate() {
        let row = &witness.bytecode().rows()[layout.bytecode_index(bits) as usize];
        let mut base = witness
            .cycle_words(cycle)
            .unwrap()
            .base_words(row.variant.unwrap().is_store(), layout.inc(bits));
        base.prev_address = execution.facts[cycle].prev_address;
        base.prev_ft2 = execution.facts[cycle].prev_ft2;
        let mut words = Words::compute(layout, row, &base, bits);
        if straddles.next_if(|record| record.cycle == cycle).is_some() {
            words.control_residual ^= 1 << 3;
        }
        layout.check_one_hot(bits).unwrap();
        LaneWitness::assemble(&words).lane_values().check().unwrap();
    }
}

fn initial_ram(image: &[(u64, u64)], memory: &MemoryLayout) -> Vec<(u64, u64)> {
    let input_start = memory.remapped_word_address(memory.input_start).unwrap();
    let mut ram = image.to_vec();
    ram.extend(
        ORIGINAL
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
            .map(|(offset, bytes)| (input_start + offset as u64, u64::from_le_bytes(*bytes))),
    );
    ram.sort_unstable_by_key(|&(index, _)| index);
    ram
}

/// The heap size that ends the tracer's RAM where a `2^LOG_K_RAM`-word RAM
/// above the lowest address ends, and that end address. The heap starts on a
/// doubleword only for an even number of program words, so `tail` has odd length.
fn ending_heap(tail: &[u32]) -> (u64, u64) {
    assert_eq!(tail.len() % 2, 1);
    let (_, _, program) = Prepared::compile(tail, 0, DATA);
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let end = memory.get_lowest_address() + (8 << LOG_K_RAM);
    (end - memory.heap_end, end)
}

fn interpreter(words: &[u32], lowest_address: u64, log_k_ram: u8, ram: &[(u64, u64)]) -> Machine {
    let program = words
        .iter()
        .enumerate()
        .map(|(index, &word)| (RAM_START_ADDRESS + 4 * index as u64, word))
        .collect::<Vec<_>>();
    let mut machine = Machine::new(
        &program,
        RAM_START_ADDRESS,
        lowest_address,
        log_k_ram,
        ram.len() + 64,
    )
    .unwrap()
    .with_misaligned_accesses();
    for &(index, word) in ram {
        machine.set_ram_word(index, word).unwrap();
    }
    machine
}

/// Steps the interpreter once per source row, requiring the same PCs, register
/// values and first doubleword, and the same ordered second words.
fn assert_interpreter_rows(
    machine: &mut Machine,
    lowest_address: u64,
    rows: &[SourceTraceRow],
    second_words: &[SecondWord],
) {
    let mut straddles = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let (record, straddle) = machine.step_with_straddle().unwrap();
        let ram = match row.ram_access() {
            RamAccess::NoOp => None,
            RamAccess::Read(read) => Some((read.address, read.value, read.value)),
            RamAccess::Write(write) => Some((write.address, write.pre_value, write.post_value)),
        };
        assert_eq!(
            (
                row.pc(),
                row.next_pc(),
                row.rs1_value(),
                row.rs2_value(),
                row.rd_pre_value(),
                row.rd_post_value(),
                ram,
            ),
            (
                record.pc,
                record.next_pc,
                record.rs1_value,
                record.rs2_value,
                record.rd_pre_value,
                record.rd_post_value,
                record.access.map(|access| (
                    lowest_address + 8 * access.word_index,
                    access.word_before,
                    access.word_after,
                )),
            ),
            "row {index}"
        );
        if let Some(second) = straddle {
            assert_eq!(second.index, record.access.unwrap().word_index + 1);
            straddles.push(SecondWord {
                row: index as u64,
                pre_value: second.before,
                post_value: second.after,
            });
        }
    }
    assert_eq!(second_words, straddles);
}

#[test]
fn source_straddles_trace_adapt_and_replay_as_one_cycle_each() {
    let prepared = Prepared::new(&[
        asm::lh(10, 5, 7),
        asm::lhu(11, 5, 7),
        asm::lw(12, 5, 5),
        asm::lwu(13, 5, 6),
        asm::ld(14, 5, 1),
        asm::sh(5, 7, 7),
        asm::sw(5, 7, 5),
        asm::sd(5, 7, 1),
        asm::ld(0, 5, 1),
    ]);
    let expected_loads = [
        0xffff_ffff_ffff_92ef,
        0x92ef,
        0xffff_ffff_92ef_cdab,
        0x3492_efcd,
        0x92ef_cdab_8967_4523,
    ];
    for (offset, expected) in expected_loads.into_iter().enumerate() {
        assert_eq!(
            prepared.output.trace[FIRST_ACCESS + offset].rd_post_value(),
            expected
        );
    }
    assert_eq!(prepared.output.trace[FIRST_ACCESS + 8].rd_post_value(), 0);
    assert_eq!(prepared.second_words.len(), 9);
    let mut bytes = ORIGINAL;
    let stored = &ORIGINAL[..8];
    for (offset, second) in prepared.second_words.iter().enumerate() {
        assert_eq!(second.row, (FIRST_ACCESS + offset) as u64);
        assert_eq!(
            second.pre_value,
            u64::from_le_bytes(bytes[8..].try_into().unwrap())
        );
        match offset {
            5 => bytes[7..9].copy_from_slice(&stored[..2]),
            6 => bytes[5..9].copy_from_slice(&stored[..4]),
            7 => bytes[1..9].copy_from_slice(stored),
            _ => {}
        }
        assert_eq!(
            second.post_value,
            u64::from_le_bytes(bytes[8..].try_into().unwrap())
        );
        assert_eq!(
            prepared.output.trace[FIRST_ACCESS + offset].ram_post_value(),
            u64::from_le_bytes(bytes[..8].try_into().unwrap())
        );
    }
    let execution = prepared.adapt(&prepared.second_words).unwrap();
    assert_eq!(execution.unaligned_accesses, 9);
    assert_eq!(execution.straddles.len(), 9);
    prepared.assert_cycles(&execution);
    let fused = prepared.fused();
    assert_eq!(fused.trace.facts, execution.facts);
    assert_eq!(fused.trace.straddles, execution.straddles);
    assert_eq!(fused.trace.unaligned_accesses, 9);
    assert_eq!(fused.dimensions, prepared.output.dimensions);
    assert_eq!(fused.final_memory, prepared.output.final_memory);
    let witness = prepared.check(&execution);
    let first = ((DATA - prepared.bytecode.lowest_address()) / 8) as usize;
    assert_eq!(
        witness.final_ram()[first],
        u64::from_le_bytes(bytes[..8].try_into().unwrap())
    );
    assert_eq!(
        witness.final_ram()[first + 1],
        u64::from_le_bytes(bytes[8..].try_into().unwrap())
    );
}

#[test]
fn source_straddling_loads_read_the_base_before_an_aliasing_write() {
    for (load, offset, expected) in [
        (asm::lh as MemoryInstruction, 7, 0xffff_ffff_ffff_92ef),
        (asm::lhu, 7, 0x92ef),
        (asm::lw, 5, 0xffff_ffff_92ef_cdab),
        (asm::lwu, 6, 0x3492_efcd),
        (asm::ld, 1, 0x92ef_cdab_8967_4523),
    ] {
        let prepared = Prepared::new(&[load(5, 5, offset)]);
        let source = prepared.output.trace[FIRST_ACCESS];
        assert_eq!(source.rs1_value(), DATA);
        assert_eq!(source.rd_pre_value(), DATA);
        assert_eq!(source.rd_post_value(), expected);
        let execution = prepared.adapt(&prepared.second_words).unwrap();
        assert_eq!(execution.unaligned_accesses, 1);
        assert_eq!(execution.straddles.len(), 1);
        assert_eq!(prepared.check(&execution).final_registers()[5], expected);
    }
}

#[test]
fn second_word_shape_errors_precede_replay_and_corrupt_words_fail_replay() {
    let prepared = Prepared::new(&[asm::ld(10, 5, 1), asm::lh(11, 5, 7), asm::addi(0, 0, 0)]);
    assert!(matches!(
        prepared.adapt(&[]),
        Err(AdapterError::SecondWord {
            cycle: FIRST_ACCESS
        })
    ));
    for bad in [
        vec![prepared.second_words[1], prepared.second_words[0]],
        vec![prepared.second_words[0], prepared.second_words[0]],
        vec![SecondWord {
            row: prepared.output.trace.len() as u64,
            ..prepared.second_words[0]
        }],
    ] {
        assert!(matches!(
            prepared.adapt(&bad),
            Err(AdapterError::SecondWordOrder)
        ));
    }
    let mut unexpected = prepared.second_words.clone();
    unexpected.push(SecondWord {
        row: (prepared.output.trace.len() - 1) as u64,
        pre_value: 0,
        post_value: 0,
    });
    assert!(
        matches!(prepared.adapt(&unexpected), Err(AdapterError::SecondWord { cycle }) if cycle == prepared.output.trace.len() - 1)
    );
    let mut corrupt = prepared.second_words.clone();
    corrupt[0].pre_value ^= 1;
    let execution = prepared.adapt(&corrupt).unwrap();
    assert!(matches!(
        prepared.witness(&execution),
        Err(BinaryJoltProverError::RamPortPreValue {
            cycle: FIRST_ACCESS,
            id,
            expected,
            found,
        }) if id.lane == 1
            && expected == prepared.second_words[0].pre_value
            && found == corrupt[0].pre_value
    ));
}

#[test]
fn straddles_at_adapter_and_backend_chunk_boundaries_preserve_aliases() {
    let serial = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let parallel = ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for boundary in [1 << 16, 1 << 18] {
        let count = boundary / 2 - 9;
        let mut tail = vec![
            asm::ld(10, 5, 1),
            asm::ld(0, 5, 1),
            asm::lui(6, (count + 0x800) >> 12),
            asm::addi(6, 6, count - ((count + 0x800) & !0xfff)),
            asm::addi(6, 6, -1),
            asm::bne(6, 0, -4),
            asm::addi(0, 0, 0),
            asm::ld(5, 5, 1),
        ];
        Prepared::address(&mut tail, 5, DATA);
        tail.extend([asm::sh(5, 7, 7), asm::ld(11, 5, 1)]);
        let prepared = serial.install(|| Prepared::new(&tail));
        assert_eq!(prepared.second_words[2].row, (boundary - 1) as u64);
        assert_eq!(
            prepared.output.trace[boundary as usize - 1].rd_post_value(),
            0x92ef_cdab_8967_4523
        );
        let execution = serial.install(|| prepared.adapt(&prepared.second_words).unwrap());
        let parallel_execution =
            parallel.install(|| prepared.adapt(&prepared.second_words).unwrap());
        assert_eq!(execution.facts, parallel_execution.facts);
        assert_eq!(execution.straddles, parallel_execution.straddles);
        assert_eq!(execution.unaligned_accesses, 5);
        assert_eq!(execution.straddles.len(), 5);
        prepared.assert_cycles(&execution);
        for pool in [&serial, &parallel] {
            let fused = pool.install(|| prepared.fused());
            assert_eq!(fused.trace.facts, execution.facts);
            assert_eq!(fused.trace.straddles, execution.straddles);
            assert_eq!(fused.trace.unaligned_accesses, 5);
        }
        let _ = prepared.check(&execution);
    }
}

#[test]
fn every_configuration_without_zicclsm_rejects_source_misalignment_before_replay() {
    let prepared = Prepared::new(&[asm::ld(10, 5, 1)]);
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|configuration| !configuration.zicclsm())
    {
        let program = preprocess_with_configuration(
            &prepared.elf,
            prepared.memory_config,
            DecodeMode::Strict,
            configuration,
        )
        .unwrap();
        let result = adapt(
            &program.bytecode,
            &program.image,
            &prepared.output.device.memory_layout,
            program.entry_pc,
            &prepared.output.trace,
            &prepared.second_words,
        );
        assert!(
            matches!(result,
                Err(AdapterError::Trace(SourceExecutionError::Source(SourceTraceError::MisalignedAccess {
                    pc, address, width: 8,
                }))) if pc == RAM_START_ADDRESS + 4 * FIRST_ACCESS as u64 && address == DATA + 1
            ),
            "configuration {configuration}"
        );
        let fused = trace_adapt(
            &prepared.elf,
            &ORIGINAL,
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        );
        assert!(
            matches!(
                fused,
                Err(AdapterError::Configuration { .. }
                    | AdapterError::Trace(SourceExecutionError::Source(
                        SourceTraceError::MisalignedAccess { .. }
                    )))
            ),
            "configuration {configuration}"
        );
        let incremental = trace_adapt_into(
            &prepared.elf,
            &ORIGINAL,
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
            |_| Ok::<_, FactEmissionError<Infallible>>(()),
        );
        assert!(
            matches!(
                incremental,
                Err(IncrementalError::Adapter(
                    AdapterError::Configuration { .. }
                        | AdapterError::Trace(SourceExecutionError::Source(
                            SourceTraceError::MisalignedAccess { .. }
                        ))
                ))
            ),
            "configuration {configuration}"
        );
    }
}

#[test]
fn first_ram_word_straddles_authenticate_words_zero_and_one() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        ..MemoryConfig::default()
    })
    .unwrap();
    let first_word = memory.get_lowest_address();
    let layout = Layout::new_with_configuration(11, 6, first_word, configuration).unwrap();
    let cases = [
        (asm::lh(5, 9, 7), 7, 2, false, 5, 0xffff_ffff_ffff_92ef),
        (asm::lhu(5, 9, 7), 7, 2, false, 5, 0x92ef),
        (asm::lw(5, 9, 5), 5, 4, false, 5, 0xffff_ffff_92ef_cdab),
        (asm::lwu(5, 9, 6), 6, 4, false, 5, 0x3492_efcd),
        (asm::ld(5, 9, 1), 1, 8, false, 5, 0x92ef_cdab_8967_4523),
        (asm::lw(0, 9, 5), 5, 4, false, 0, 0),
        (asm::sh(9, 0, 7), 7, 2, true, 0, 0),
        (asm::sw(9, 0, 5), 5, 4, true, 0, 0),
        (asm::sd(9, 6, 1), 1, 8, true, 6, u64::MAX),
    ];
    let displacement = -i32::try_from(RAM_START_ADDRESS - first_word).unwrap();
    let prelude = [
        asm::auipc(9, 0),
        asm::addi(9, 9, displacement),
        asm::addi(6, 0, -1),
    ];
    let mut words = prelude.to_vec();
    words.extend(cases.iter().map(|case| case.0));
    words.push(asm::jolt_success());
    let instructions = words
        .iter()
        .enumerate()
        .map(|(index, &word)| {
            decode_instruction(
                word,
                RAM_START_ADDRESS + 4 * index as u64,
                false,
                &configuration.source_profile(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
    let mut rows: Vec<_> = [
        (None, 9, 0, RAM_START_ADDRESS),
        (
            Some(RegisterRead {
                register: 9,
                value: RAM_START_ADDRESS,
            }),
            9,
            RAM_START_ADDRESS,
            first_word,
        ),
        (
            Some(RegisterRead {
                register: 0,
                value: 0,
            }),
            6,
            0,
            u64::MAX,
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (rs1, register, pre_value, post_value))| {
        let pc = RAM_START_ADDRESS + 4 * index as u64;
        SourceTraceRow::new(
            index as u32,
            pc,
            pc + 4,
            RegisterState {
                rs1,
                rs2: None,
                rd: Some(RegisterWrite {
                    register,
                    pre_value,
                    post_value,
                }),
            },
            RamAccess::NoOp,
        )
    })
    .collect();
    let mut second_words = Vec::new();
    let mut bytes = ORIGINAL;
    let mut previous = 0;
    for (offset, &(_, address, width, store, register, result)) in cases.iter().enumerate() {
        let first_before = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let second_before = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        if store {
            bytes[address..address + width].copy_from_slice(&result.to_le_bytes()[..width]);
        }
        let first_after = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let index = offset + prelude.len();
        rows.push(SourceTraceRow::new(
            index as u32,
            RAM_START_ADDRESS + 4 * index as u64,
            RAM_START_ADDRESS + 4 * (index + 1) as u64,
            RegisterState {
                rs1: Some(RegisterRead {
                    register: 9,
                    value: first_word,
                }),
                rs2: store.then_some(RegisterRead {
                    register,
                    value: result,
                }),
                rd: (!store).then_some(RegisterWrite {
                    register,
                    pre_value: if register == 0 { 0 } else { previous },
                    post_value: result,
                }),
            },
            if store {
                RamAccess::Write(RamWrite {
                    address: first_word,
                    pre_value: first_before,
                    post_value: first_after,
                })
            } else {
                RamAccess::Read(RamRead {
                    address: first_word,
                    value: first_before,
                })
            },
        ));
        second_words.push(SecondWord {
            row: index as u64,
            pre_value: second_before,
            post_value: u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        });
        if !store && register != 0 {
            previous = result;
        }
    }
    let initial = vec![
        (0, u64::from_le_bytes(ORIGINAL[..8].try_into().unwrap())),
        (1, u64::from_le_bytes(ORIGINAL[8..].try_into().unwrap())),
    ];
    let mut machine = interpreter(&words, first_word, 6, &initial);
    assert_interpreter_rows(&mut machine, first_word, &rows, &second_words);
    let execution = adapt(
        &bytecode,
        &initial,
        &memory,
        RAM_START_ADDRESS,
        &rows,
        &second_words,
    )
    .unwrap();
    assert_eq!(execution.unaligned_accesses, 9);
    assert_eq!(execution.straddles.len(), 9);
    assert!(execution
        .straddles
        .iter()
        .all(|event| event.words.first_address == first_word));
    let witness = replay(&bytecode, &execution, &memory, initial).unwrap();
    assert_eq!(
        witness.final_ram()[0],
        u64::from_le_bytes(bytes[..8].try_into().unwrap())
    );
    assert_eq!(
        witness.final_ram()[1],
        u64::from_le_bytes(bytes[8..].try_into().unwrap())
    );
    for index in 0..2 {
        assert_eq!(
            witness.final_ram()[index],
            machine.ram_word(index as u64).unwrap()
        );
    }
    check_rows(&witness, &execution);
}

#[test]
fn source_accesses_at_every_offset_match_the_interpreter() {
    let loads: [MemoryInstruction; 7] = [
        asm::lb,
        asm::lbu,
        asm::lh,
        asm::lhu,
        asm::lw,
        asm::lwu,
        asm::ld,
    ];
    let stores: [MemoryInstruction; 4] = [asm::sb, asm::sh, asm::sw, asm::sd];
    let nop = asm::addi(0, 0, 0);
    let tails = loads
        .iter()
        .map(|load| {
            (0..8)
                .map(|offset| load(10 + offset, 5, i32::from(offset)))
                .chain([nop])
                .collect()
        })
        .chain(stores.iter().map(|store| {
            (0..8)
                .map(|offset| store(5, 7 + offset % 2, i32::from(offset)))
                .chain([nop])
                .collect()
        }))
        .chain([
            vec![asm::lh(5, 5, 7)],
            vec![asm::lhu(5, 5, 7)],
            vec![asm::lw(5, 5, 5)],
            vec![asm::lwu(5, 5, 6)],
            vec![asm::ld(5, 5, 1)],
        ])
        .collect::<Vec<Vec<u32>>>();
    let mut second_words = 0;
    for tail in &tails {
        let (heap_size, end) = ending_heap(tail);
        for data in [DATA, end - 16] {
            let prepared = Prepared::with_data(tail, heap_size, data);
            assert_eq!(
                MemoryLayout::try_new(&prepared.memory_config)
                    .unwrap()
                    .heap_end,
                end
            );
            prepared.assert_matches_interpreter();
            second_words += prepared.second_words.len();
        }
    }
    assert_eq!(second_words, 2 * (15 + 11 + 5));
}

#[test]
fn source_and_interpreter_reject_straddles_past_ram() {
    let mut cases = 0;
    for (form, width, store) in [
        (asm::lh as MemoryInstruction, 2, false),
        (asm::lhu, 2, false),
        (asm::lw, 4, false),
        (asm::lwu, 4, false),
        (asm::ld, 8, false),
        (asm::sh, 2, true),
        (asm::sw, 4, true),
        (asm::sd, 8, true),
    ] {
        for offset in 9 - width..8 {
            let tail = [if store {
                form(5, 7, 8 + i32::from(offset))
            } else {
                form(10, 5, 8 + i32::from(offset))
            }];
            let (heap_size, end) = ending_heap(&tail);
            let (words, elf, program) = Prepared::compile(&tail, heap_size, end - 16);
            let address = end - 8 + u64::from(offset);
            let error =
                trace(&elf, &ORIGINAL, &program.memory_config, DecodeMode::Strict).unwrap_err();
            assert!(
                matches!(error, AdapterError::Trace(SourceExecutionError::Source(SourceTraceError::OutOfBounds { pc, address: actual }))
                    if pc == RAM_START_ADDRESS + 4 * FIRST_ACCESS as u64 && actual == address),
                "{error:?}"
            );
            let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
            let mut machine = interpreter(
                &words,
                program.bytecode.lowest_address(),
                LOG_K_RAM,
                &initial_ram(&program.image, &memory),
            );
            machine.run(FIRST_ACCESS).unwrap();
            assert_eq!(
                machine.step(),
                Err(InterpreterError::OutsideRam { address, width })
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 26);
}
