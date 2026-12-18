use binary_jolt_arith::TraceExponent;
use std::collections::BTreeMap;

use binary_jolt_arith::{Configuration, LaneWitness};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode, SecondWord, SourceTraceRow};
use binary_jolt_prover::{
    commitment::transparent::TransparentBits, error::BinaryJoltProverError,
    plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{adapt, preprocess, trace, trace_adapt, AdapterError, Execution};
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::TraceOutput;
use jolt_riscv::{RamAccess, RegisterState, SourceInstructionKind as Kind};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "the maintained encoder also serves instruction kinds outside these fixtures"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
pub mod asm;

pub const ENTRY: u64 = RAM_START_ADDRESS;
pub const DATA: u64 = ENTRY + 0x1000;

pub struct Fixture {
    pub words: Vec<u32>,
    pub inputs: Vec<u8>,
    pub mode: DecodeMode,
    pub config: MemoryConfig,
}

impl Fixture {
    pub fn new(words: Vec<u32>) -> Self {
        Self {
            words,
            inputs: Vec::new(),
            mode: DecodeMode::Strict,
            config: MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 256,
                heap_size: 0x2000,
                program_size: None,
            },
        }
    }

    pub fn elf(&self) -> Vec<u8> {
        build_elf64(&self.words, &[], StrtabOrder::GnuLd)
    }

    pub fn prepare(&self) -> Prepared {
        let elf = self.elf();
        let program = preprocess(&elf, self.config, self.mode).unwrap();
        let (output, second_words) =
            trace(&elf, &self.inputs, &program.memory_config, self.mode).unwrap();
        let memory_config = program.memory_config;
        let preprocessing = ProverPreprocessing::new(
            program.bytecode,
            program.image,
            MachineConfig::default(),
            (),
            program.entry_pc,
        )
        .unwrap();
        let decoded =
            decode_elf_with_mode(&elf, &Configuration::RV64I.source_profile(), self.mode).unwrap();
        for row in output.trace.as_slice() {
            let instruction = &decoded.instructions[row.instruction_index() as usize];
            let operands = instruction.row().operands;
            let index = preprocessing
                .statics()
                .bytecode
                .bytecode()
                .index_of_pc(row.pc())
                .unwrap();
            let bytecode = &preprocessing.statics().bytecode.bytecode().rows()[index];
            assert_eq!(row.pc(), instruction.row().address as u64);
            assert_eq!(row.registers().rs1.map(|read| read.register), operands.rs1);
            assert_eq!(row.registers().rs2.map(|read| read.register), operands.rs2);
            assert_eq!(row.registers().rd.map(|write| write.register), operands.rd);
            let rs1 = operands.rs1.unwrap_or(0);
            let rs2 = operands.rs2.unwrap_or(0);
            let rd = operands.rd.unwrap_or(0);
            let expected_ports = match instruction.kind() {
                Kind::LB
                | Kind::LH
                | Kind::LW
                | Kind::LD
                | Kind::LBU
                | Kind::LHU
                | Kind::LWU
                | Kind::JALR => (0, rs1, rd),
                Kind::SB | Kind::SH | Kind::SW | Kind::SD => (0, rs1, rs2),
                Kind::SLL | Kind::SRL | Kind::SRA | Kind::SLLW | Kind::SRLW | Kind::SRAW => {
                    (rs2, rs1, rd)
                }
                Kind::SLLI | Kind::SRLI | Kind::SRAI | Kind::SLLIW | Kind::SRLIW | Kind::SRAIW => {
                    (0, rs1, rd)
                }
                Kind::LUI => (0, 0, rd),
                _ => (rs1, rs2, rd),
            };
            assert_eq!(
                (bytecode.rs1, bytecode.rs2, bytecode.rd),
                expected_ports,
                "normalized ports for {:?} at {:#x}",
                instruction.kind(),
                row.pc()
            );
            assert_eq!(
                bytecode.variant.unwrap().access().is_some(),
                !matches!(row.ram_access(), RamAccess::NoOp)
            );
        }
        Prepared {
            elf,
            preprocessing,
            output,
            second_words,
            memory_config,
            inputs: self.inputs.clone(),
            mode: self.mode,
        }
    }

    pub fn complete(&self) -> Completed {
        let prepared = self.prepare();
        let execution = prepared.adapt(prepared.output.trace.as_slice()).unwrap();
        let chunked = prepared
            .trace_adapt(prepared.preprocessing.program().metadata().entry_pc)
            .unwrap();
        assert_eq!(chunked.trace.facts, execution.facts);
        assert_eq!(chunked.trace.log_K_ram, execution.log_K_ram);
        assert_eq!(chunked.dimensions, prepared.output.dimensions);
        assert_eq!(chunked.device, prepared.output.device);
        assert_eq!(chunked.final_memory, prepared.output.final_memory);
        let witness = prepared.witness(&execution).unwrap();
        let completed = Completed {
            prepared,
            execution,
            witness,
        };
        completed
            .prepared
            .check(&completed.execution, &completed.witness);
        completed
    }
}

pub struct Prepared {
    pub elf: Vec<u8>,
    pub preprocessing: ProverPreprocessing<TransparentBits>,
    pub output: TraceOutput<Vec<SourceTraceRow>>,
    pub second_words: Vec<SecondWord>,
    pub memory_config: MemoryConfig,
    pub inputs: Vec<u8>,
    pub mode: DecodeMode,
}

impl Prepared {
    pub fn trace_adapt(&self, entry_pc: u64) -> Result<TraceOutput<Execution>, AdapterError> {
        trace_adapt(
            &self.elf,
            &self.inputs,
            &self.memory_config,
            self.mode,
            self.preprocessing.statics().bytecode.bytecode(),
            &self.preprocessing.image(),
            entry_pc,
        )
    }

    pub fn adapt(&self, rows: &[SourceTraceRow]) -> Result<Execution, AdapterError> {
        adapt(
            self.preprocessing.statics().bytecode.bytecode(),
            &self.preprocessing.image(),
            &self.output.device.memory_layout,
            self.preprocessing.program().metadata().entry_pc,
            rows,
            &self.second_words,
        )
    }

    pub fn statement(&self) -> Statement {
        Statement {
            continuation: None,
            device: self.output.device.clone(),
        }
    }

    pub fn witness(
        &self,
        execution: &Execution,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let statement = self.statement();
        let checked = CheckedInputs::of_statement(
            self.preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
            execution.log_K_ram,
            execution.final_pc(),
        )?;
        BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            self.preprocessing.statics().bytecode.clone(),
            &execution.facts,
            self.preprocessing.initial_ram(&checked),
        )
    }

    pub fn check(&self, execution: &Execution, witness: &BinaryJoltWitness) {
        for (source, fact) in self.output.trace.as_slice().iter().zip(&execution.facts) {
            assert_eq!(
                fact.bytecode_index as usize,
                self.preprocessing
                    .statics()
                    .bytecode
                    .bytecode()
                    .index_of_pc(source.pc())
                    .unwrap()
            );
        }
        for (cycle, bits) in witness.bits().iter().enumerate() {
            let index = witness.layout().bytecode_index(bits) as usize;
            let row = &witness.bytecode().rows()[index];
            let base = witness
                .cycle_words(cycle)
                .unwrap()
                .base_words(row.variant.unwrap().is_store(), witness.layout().inc(bits));
            witness.layout().check_one_hot(bits).unwrap();
            let checked = LaneWitness::compute(witness.layout(), row, &base, bits)
                .lane_values()
                .check();
            assert!(
                checked.is_ok(),
                "cycle {cycle} at {:#x}: {checked:?}",
                row.pc
            );
            assert_eq!(
                execution.facts[cycle].bytecode_index as usize,
                witness.bytecode().index_of_pc(row.pc).unwrap()
            );
        }
        let memory: BTreeMap<_, _> = self
            .output
            .final_memory
            .as_ref()
            .unwrap()
            .bytes
            .iter()
            .copied()
            .collect();
        let layout = &self.output.device.memory_layout;
        let mask_end = layout.remapped_word_address(ENTRY).unwrap() as usize;
        for (index, &word) in witness.final_ram().iter().enumerate().skip(mask_end) {
            let address = witness.layout().lowest_address() + 8 * index as u64;
            let expected = u64::from_le_bytes(std::array::from_fn(|offset| {
                memory.get(&(address + offset as u64)).copied().unwrap_or(0)
            }));
            assert_eq!(word, expected, "final RAM word {index}");
        }
        for &address in memory.keys() {
            assert!(
                (address - witness.layout().lowest_address()) / 8
                    < witness.final_ram().len() as u64
            );
        }
    }
}

pub struct Completed {
    pub prepared: Prepared,
    pub execution: Execution,
    pub witness: BinaryJoltWitness,
}

pub fn address(words: &mut Vec<u32>, rd: u8, address: u64) {
    let upper = (address + 0x800) & !0xfff;
    words.extend([
        asm::lui(rd, (upper as u32 as i32) >> 12),
        asm::slli(rd, rd, 32),
        asm::srli(rd, rd, 32),
        asm::addi(rd, rd, (address as i64 - upper as i64) as i32),
    ]);
}

pub fn replace(
    row: SourceTraceRow,
    index: u32,
    registers: RegisterState,
    ram: RamAccess,
) -> SourceTraceRow {
    SourceTraceRow::new(index, row.pc(), row.next_pc(), registers, ram)
}
