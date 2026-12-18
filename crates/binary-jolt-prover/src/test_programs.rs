//! The small RISC-V test programs and their proving fixtures: each program's
//! words, its interpreted run, and the statement, preprocessing and witness
//! built from that run. The prover's integration tests and the BinaryJoltQed
//! fixture generator share them through the `test-programs` feature.
#![expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]
#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use std::sync::Arc;

use self::{interp::Machine, replay::State};
use crate::commitment::{transparent::TransparentBits, BitsCommitmentProver};
use crate::key::StaticBytecode;
use crate::plane::BinaryJoltWitness;
use crate::prover::ProverPreprocessing;
use binary_jolt_arith::bytecode::ApertureError;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{
    Bytecode, BytecodeError, BytecodeRow, Configuration, CycleFacts, Layout, TraceExponent, Variant,
};
use binary_jolt_isa::{decode_instruction, INSTRUCTION_BYTES};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};

#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
pub mod asm;
#[path = "../../binary-jolt-arith/tests/suite/common/harness.rs"]
pub mod harness;
#[path = "../../binary-jolt-arith/tests/suite/common/interp.rs"]
pub mod interp;
#[path = "../../binary-jolt-arith/tests/suite/common/replay.rs"]
pub mod replay;

/// A small RV64I test program.
#[derive(Clone, Copy, Debug)]
pub enum Program {
    CountingLoop,
    /// The counting loop ending at `ebreak`, a panicking run.
    CountingLoopPanics,
    ByteCopy,
    CallsReturns,
    ShiftXor,
    BranchLadder,
    Separating,
    /// The counting loop to 3000: a branch every other cycle, for a bridge
    /// class lane with thousands of records.
    LongCountingLoop,
}
/// The programs the protocol suites run over.
pub const PROGRAMS: [Program; 5] = [
    Program::CountingLoop,
    Program::ByteCopy,
    Program::CallsReturns,
    Program::ShiftXor,
    Program::BranchLadder,
];
impl Program {
    /// The program's name in test and fixture output.
    pub fn name(self) -> &'static str {
        match self {
            Self::CountingLoop => "counting_loop",
            Self::CountingLoopPanics => "counting_loop_panics",
            Self::ByteCopy => "byte_copy",
            Self::CallsReturns => "calls_returns",
            Self::ShiftXor => "shift_xor",
            Self::BranchLadder => "branch_ladder",
            Self::Separating => "separating",
            Self::LongCountingLoop => "long_counting_loop",
        }
    }
    /// The program's instruction words, from `RAM_START_ADDRESS` on.
    pub fn words(self) -> Vec<u32> {
        match self {
            Self::CountingLoop => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(1, 0, 0),
                asm::addi(3, 0, 3),
                asm::addi(1, 1, 1),
                asm::blt(1, 3, -4),
                asm::jolt_success(),
            ],
            Self::LongCountingLoop => {
                let mut words = Self::CountingLoop.words();
                words[3] = asm::lui(3, 1);
                words.insert(4, asm::addi(3, 3, -1096));
                words
            }
            Self::CountingLoopPanics => {
                let mut words = Self::CountingLoop.words();
                *words.last_mut().unwrap() = asm::ebreak();
                words
            }
            Self::ByteCopy => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(5, 2, -24),
                asm::addi(6, 2, -16),
                asm::lb(1, 5, 0),
                asm::sb(6, 1, 0),
                asm::lh(1, 5, 0),
                asm::sh(6, 1, 0),
                asm::lw(1, 5, 0),
                asm::sw(6, 1, 0),
                asm::ld(1, 5, 0),
                asm::sd(6, 1, 0),
                asm::lbu(7, 5, 0),
                asm::lhu(8, 5, 0),
                asm::lwu(9, 5, 0),
                asm::lb(0, 5, 0),
                asm::lh(0, 5, 0),
                asm::lw(0, 5, 0),
                asm::ld(0, 5, 0),
                asm::jolt_success(),
            ],
            Self::CallsReturns => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(1, 0, 5),
                asm::addi(3, 0, 2),
                asm::jal(5, 12),
                asm::auipc(7, 0),
                asm::jalr(6, 7, 64),
                asm::add(10, 1, 3),
                asm::sub(11, 1, 3),
                asm::addw(12, 1, 3),
                asm::addiw(13, 1, -2),
                asm::subw(14, 1, 3),
                asm::and(15, 1, 3),
                asm::andi(16, 1, 3),
                asm::or(17, 1, 3),
                asm::ori(18, 1, 8),
                asm::xor(19, 1, 3),
                asm::xori(20, 1, 7),
                asm::lui(21, 1),
                asm::fence(0, 0),
                asm::jalr(0, 5, 0),
                asm::jolt_success(),
            ],
            Self::ShiftXor => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(1, 0, -9),
                asm::addi(3, 0, 3),
                asm::sll(4, 1, 3),
                asm::xor(1, 1, 4),
                asm::srl(4, 1, 3),
                asm::xor(1, 1, 4),
                asm::sra(4, 1, 3),
                asm::xor(1, 1, 4),
                asm::slli(4, 1, 5),
                asm::srli(5, 4, 2),
                asm::srai(6, 1, 4),
                asm::sllw(7, 1, 3),
                asm::srlw(8, 1, 3),
                asm::sraw(9, 1, 3),
                asm::slliw(10, 1, 2),
                asm::srliw(11, 1, 2),
                asm::sraiw(12, 1, 2),
                asm::xor(1, 5, 12),
                asm::jolt_success(),
            ],
            Self::Separating => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(1, 0, 83),
                asm::addi(3, 0, 37),
                asm::addi(4, 0, -29),
                asm::addi(5, 0, 701),
                asm::addi(6, 0, 913),
                asm::addi(7, 2, -16),
                asm::addi(9, 0, 271),
                asm::addi(10, 0, 419),
                asm::sb(7, 4, 3),
                asm::lbu(6, 7, 3),
                asm::sll(5, 1, 3),
                asm::slt(4, 6, 1),
                asm::bne(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::beq(5, 6, 8),
                asm::addi(8, 0, 113),
                asm::auipc(9, 0),
                asm::jalr(10, 9, 9),
                asm::jolt_success(),
            ],
            Self::BranchLadder => vec![
                asm::auipc(2, 0),
                asm::addi(2, 2, -8),
                asm::addi(1, 0, -1),
                asm::addi(3, 0, 1),
                asm::slt(4, 1, 3),
                asm::slti(5, 1, 1),
                asm::sltu(6, 1, 3),
                asm::sltiu(7, 3, -1),
                asm::beq(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::bne(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::blt(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::bge(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::bltu(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::bgeu(1, 3, 8),
                asm::addi(0, 0, 0),
                asm::jal(0, 4),
                asm::jolt_success(),
            ],
        }
    }
}

/// A committed-program fixture; the reference batches replay batch `memory.image`.
pub fn program_fixture(
    program: Program,
    log_T: u8,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    program_fixture_in(program, log_T, ProgramMode::Committed)
}
pub fn program_fixture_in(
    program: Program,
    log_T: u8,
    mode: ProgramMode,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    program_fixture_under(program, log_T, mode, Configuration::RV64I)
}
/// A fixture whose bytecode is lowered under `configuration`, at the least
/// bytecode and RAM exponents that hold it.
pub fn program_fixture_under(
    program: Program,
    log_T: u8,
    mode: ProgramMode,
    configuration: Configuration,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    let (statement, preprocessing, witness, _) =
        program_words_fixture_with_facts(program, log_T, program.words(), 3, mode, configuration);
    (statement, preprocessing, witness)
}
/// [`program_fixture_under`] with the facts its witness was built from.
pub fn program_facts_under(
    program: Program,
    log_T: u8,
    mode: ProgramMode,
    configuration: Configuration,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    program_words_fixture_with_facts(program, log_T, program.words(), 3, mode, configuration)
}
/// The fixture of `words` run as `program_kind`, with the facts its witness was built from.
/// `iterations` is the counting loop's expected final counter.
pub fn program_words_fixture_with_facts<
    S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>,
>(
    program_kind: Program,
    log_T: u8,
    words: Vec<u32>,
    iterations: u32,
    mode: ProgramMode,
    configuration: Configuration,
) -> (
    Statement,
    ProverPreprocessing<S>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    let program_size = (words.len() as u64 * INSTRUCTION_BYTES).next_multiple_of(8);
    let image_end = 4 + words.len().div_ceil(2);
    let a = configuration
        .min_log_ram()
        .max(image_end.next_power_of_two().trailing_zeros() as usize);
    // A configuration whose least RAM exponent exceeds the program's own needs
    // heap words for the statement to admit that exponent.
    let natural = 5_usize.max(image_end.next_power_of_two().trailing_zeros() as usize);
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: if a > natural { 8 << a } else { 0 },
        program_size: Some(program_size),
    })
    .unwrap();
    let program: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(i, word)| (RAM_START_ADDRESS + INSTRUCTION_BYTES * i as u64, *word))
        .collect();
    let (_, bytecode) = least_bytecode(
        &program,
        a,
        memory_layout.get_lowest_address(),
        configuration,
    );
    let bytecode = Arc::new(bytecode);
    let device = JoltDevice {
        inputs: if matches!(program_kind, Program::ByteCopy) {
            vec![0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]
        } else {
            vec![0x12, 0x34]
        },
        outputs: vec![],
        panic: matches!(program_kind, Program::CountingLoopPanics),
        memory_layout,
        ..JoltDevice::default()
    };
    let mut statement = Statement {
        continuation: None,
        device,
    };
    let image: Vec<_> = words
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| {
            let value = u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32);
            (4 + i as u64, value)
        })
        .collect();
    let config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    // The committed RV64I counting-loop audits extend past the fixture's T20 limit.
    let preprocessing = if matches!(program_kind, Program::CountingLoop)
        && configuration == Configuration::RV64I
        && mode == ProgramMode::Committed
        && S::BACKEND_ID == Some(1)
        && log_T > 20
    {
        let row = rows::benchmark(configuration, 2).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        ProverPreprocessing::<S>::admitted(
            Arc::clone(&bytecode),
            image,
            config,
            (),
            &admission,
            RAM_START_ADDRESS,
        )
    } else {
        ProverPreprocessing::<S>::new(Arc::clone(&bytecode), image, config, (), RAM_START_ADDRESS)
    }
    .unwrap();
    let last_pc = program.last().unwrap().0;
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(log_T)).unwrap(),
        a as u8,
        last_pc,
    )
    .unwrap();
    let layout = checked.layout().clone();
    let initial_ram = preprocessing.initial_ram(&checked);
    let mut initial = State::new(RAM_START_ADDRESS);
    for &(index, value) in &initial_ram {
        initial.set_ram_word(index, value);
    }
    // The RV64I oracle decodes branch targets, so it needs a base instruction
    // at extension PCs even though the fixture executes those rows separately.
    let oracle_program = configuration.m().then(|| {
        program
            .iter()
            .map(|&(pc, word)| {
                let index = bytecode.index_of_pc(pc).unwrap();
                let word = if fixture_extension_row(&bytecode, index).is_some() {
                    asm::addi(0, 0, 0)
                } else {
                    word
                };
                (pc, word)
            })
            .collect::<Vec<_>>()
    });
    let mut machine = harness::machine(
        oracle_program.as_deref().unwrap_or(&program),
        &layout,
        &initial,
    );
    let facts: Vec<_> = (0..(1_usize << log_T))
        .map(|_| fixture_step(&mut machine, &bytecode))
        .collect();
    if matches!(program_kind, Program::ByteCopy | Program::Separating) {
        statement.device.outputs = machine.ram_word(1).unwrap().to_le_bytes().to_vec();
        if matches!(program_kind, Program::ByteCopy) {
            assert_eq!(statement.device.outputs, statement.device.inputs);
        }
    }
    assert_eq!(machine.pc(), last_pc);
    if matches!(program_kind, Program::CountingLoop) {
        assert_eq!(machine.registers()[1], u64::from(iterations));
    }
    let witness = BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &facts,
        initial_ram,
    )
    .unwrap();
    let trace = replay::replay(
        witness.layout(),
        witness.bytecode(),
        witness.bits(),
        &initial,
        witness.final_pc(),
    )
    .unwrap();
    assert_eq!(trace.final_state.pc, machine.pc());
    for (index, word) in witness.final_ram().iter().enumerate() {
        assert_eq!(
            *word,
            trace
                .final_state
                .ram
                .get(&(index as u64))
                .copied()
                .unwrap_or(0)
        );
    }
    (statement, preprocessing, witness, facts)
}

fn fixture_extension_row(bytecode: &Bytecode, index: usize) -> Option<&BytecodeRow> {
    if !bytecode.configuration().m() {
        return None;
    }
    let row = &bytecode.rows()[index];
    let mul = row.mode.and_then(MOpcode::from_mode).is_some();
    let discarded = row.variant == Some(Variant::NOOP) && bytecode.family_opcode(index).is_some();
    (mul || discarded).then_some(row)
}

fn fixture_step(machine: &mut Machine, bytecode: &Bytecode) -> CycleFacts {
    let index = bytecode.index_of_pc(machine.pc()).unwrap();
    let Some(row) = fixture_extension_row(bytecode, index) else {
        return harness::facts(&machine.step().unwrap(), index);
    };
    let registers = machine.registers();
    let rs1_value = registers[usize::from(row.rs1)];
    let rs2_value = registers[usize::from(row.rs2)];
    let rd_pre_value = registers[usize::from(row.rd)];
    let rd_post_value = row
        .mode
        .and_then(MOpcode::from_mode)
        .map_or(0, |opcode| opcode.encode(rs1_value, rs2_value).rd);
    machine.set_register(row.rd, rd_post_value).unwrap();
    machine.set_pc(row.fall_through_pc);
    CycleFacts {
        bytecode_index: u32::try_from(index).unwrap(),
        rs1_value,
        rs2_value,
        rd_pre_value,
        rd_post_value,
        next_pc: row.fall_through_pc,
        ..CycleFacts::default()
    }
}

/// Lowers `program` under `configuration` at the least bytecode exponent that
/// holds its text and expansion rows.
pub fn least_bytecode(
    program: &[(u64, u32)],
    log_K_ram: usize,
    lowest_address: u64,
    configuration: Configuration,
) -> (Layout, Bytecode) {
    let instructions = program
        .iter()
        .map(|&(pc, word)| {
            decode_instruction(word, pc, false, &configuration.source_profile()).unwrap()
        })
        .collect::<Vec<_>>();
    let mut log_K = program.len().max(2).next_power_of_two().ilog2() as usize;
    loop {
        let layout =
            Layout::new_with_configuration(log_K, log_K_ram, lowest_address, configuration)
                .unwrap();
        match Bytecode::preprocess(&instructions, &layout) {
            Err(BytecodeError::PcRange(ApertureError::Extent { .. })) => log_K += 1,
            result => return (layout, result.unwrap()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{program_words_fixture_with_facts, Program};
    use crate::{backend::BinaryJoltBackend, prover::prove};
    use binary_jolt_arith::{integer::MOpcode, Addon, Configuration};
    use binary_jolt_verifier::{
        program::ProgramMode,
        verifier::{verify, ByteAdmission, Single, VerifyRequest},
        whir::WhirBits,
    };

    // keep: (b) the RV64IM fixture executes its MUL words and proves on the CPU
    #[test]
    fn configured_counting_loop_executes_mul() {
        let program = Program::CountingLoop;
        let mut words = program.words();
        let halt = words.pop().unwrap();
        words.extend([0x0231_82b3, 0x0231_82b3, halt]); // MUL x5, x3, x3
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            program,
            8,
            words,
            3,
            ProgramMode::Committed,
            Configuration::RV64I.with(Addon::M),
        );
        assert_eq!(witness.final_registers()[5], 9);
        assert_eq!(
            witness
                .integer_records()
                .unwrap()
                .cycles(MOpcode::MUL)
                .len(),
            2
        );
        let proof = prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
    }

    // keep: (b) custom RV64IM fixtures execute MUL and retain their records
    #[test]
    fn rv64im_fixture_executes_mul() {
        let mut words = Program::CountingLoop.words();
        let halt = words.pop().unwrap();
        words.extend([0x0231_82b3, 0x0231_82b3, halt]);
        let (_, _, witness, facts) = program_words_fixture_with_facts::<WhirBits>(
            Program::CountingLoop,
            8,
            words,
            3,
            ProgramMode::Committed,
            Configuration::RV64I.with(Addon::M),
        );
        assert_eq!(
            witness.integer_records().unwrap().counts()[MOpcode::MUL as usize],
            2
        );
        assert_eq!(
            facts.iter().filter(|fact| fact.rd_post_value == 9).count(),
            2
        );
    }
}
