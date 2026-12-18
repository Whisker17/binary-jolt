use binary_jolt_arith::{Addon, Configuration, CycleFacts, TraceExponent, Variant};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    plane::BinaryJoltWitness,
    prover::ProverPreprocessing,
};
use binary_jolt_trace::preprocess_with_configuration;
#[cfg(not(test))]
use binary_jolt_trace::trace_adapt;
use binary_jolt_verifier::{
    admission::Admission,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::asm;
#[cfg(test)]
use crate::segment_replay::trace_adapt;

pub struct Prepared<S: BitsCommitmentProver = TransparentBits> {
    pub preprocessing: ProverPreprocessing<S>,
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
}

pub fn binary_word(opcode: u32, funct7: u32, funct3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (funct7 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

/// Real architectural instructions, including every selected family's flavour.
pub fn guest_words(configuration: Configuration) -> Vec<u32> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 5),
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 7),
        asm::addi(7, 0, 4),
    ];
    if configuration.zbc() {
        words.extend([
            binary_word(0x33, 5, 1, 12, 2, 4),
            binary_word(0x33, 5, 3, 13, 2, 4),
            binary_word(0x33, 5, 2, 14, 2, 4),
            binary_word(0x33, 5, 1, 0, 2, 4),
        ]);
    }
    if configuration.xgf128() {
        words.extend([
            binary_word(0xb, 0x60, 0, 8, 2, 4),
            binary_word(0xb, 0x60, 1, 8, 2, 4),
            binary_word(0xb, 0x60, 2, 8, 2, 4),
        ]);
    }
    if configuration.m() {
        words.extend([
            binary_word(0x33, 1, 0, 10, 2, 4),
            binary_word(0x33, 1, 4, 11, 10, 2),
        ]);
    }
    if configuration.zicclsm() {
        words.extend([
            asm::auipc(18, 1),
            asm::addi(19, 0, 7),
            asm::sd(18, 19, 7),
            asm::ld(19, 18, 7),
        ]);
    }
    words.push(asm::jolt_success());
    words
}

pub fn configurations() -> impl Iterator<Item = Configuration> {
    Configuration::ALL
        .into_iter()
        .filter(|c| !c.xkeccak() && (c.zbc() || c.xgf128()))
}

pub fn prepare(configuration: Configuration, mode: ProgramMode) -> Prepared {
    prepare_with_scheme::<TransparentBits>(
        configuration,
        mode,
        (),
        &Admission::fixture::<TransparentBits>(configuration, mode),
    )
}

pub fn prepare_with_scheme<S: BitsCommitmentProver>(
    configuration: Configuration,
    mode: ProgramMode,
    scheme: S::ProverSetup,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    let elf = build_elf64(&guest_words(configuration), &[], StrtabOrder::GnuLd);
    prepare_elf_with_scheme::<S>(&elf, configuration, mode, &[], scheme, admission)
}

pub fn prepare_elf(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
) -> Prepared {
    prepare_elf_with_scheme::<TransparentBits>(
        elf,
        configuration,
        mode,
        input,
        (),
        &Admission::fixture::<TransparentBits>(configuration, mode),
    )
}

pub fn prepare_elf_with_scheme<S: BitsCommitmentProver>(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
    scheme: S::ProverSetup,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    prepare_elf_padded_with_scheme::<S>(elf, configuration, mode, input, scheme, None, admission)
}

/// Extends the trace with stall cycles at its `jolt.success` halt to the requested trace exponent.
/// The guest's executed work, register state and family record counts are retained.
#[expect(non_snake_case, reason = "RAM dimensions follow protocol notation")]
pub fn prepare_elf_padded_with_scheme<S: BitsCommitmentProver>(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
    scheme: S::ProverSetup,
    padded_log_T: Option<u8>,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    prepare_elf_configured_with_scheme(
        elf,
        configuration,
        mode,
        input,
        scheme,
        memory,
        padded_log_T,
        admission,
    )
}

/// Prepares one trace under the supplied memory geometry, optionally extending its final stall.
#[expect(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "RAM dimensions follow protocol notation; the admission joins the preparation inputs"
)]
pub fn prepare_elf_configured_with_scheme<S: BitsCommitmentProver>(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
    scheme: S::ProverSetup,
    memory: MemoryConfig,
    padded_log_T: Option<u8>,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    let program =
        preprocess_with_configuration(elf, memory, DecodeMode::Strict, configuration).unwrap();
    let config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<S>::admitted(
        program.bytecode,
        program.image,
        config,
        scheme,
        admission,
        program.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    let memory = MemoryConfig {
        program_size: Some(
            program
                .memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        ),
        ..program.memory_config
    };
    let mut output = trace_adapt(
        elf,
        input,
        &memory,
        DecodeMode::Strict,
        preprocessing.statics().bytecode.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .unwrap();
    if let Some(log_T) = padded_log_T {
        let cycles = 1usize.checked_shl(u32::from(log_T)).unwrap();
        assert!(cycles >= output.trace.facts.len());
        let bytecode = preprocessing.statics().bytecode.bytecode();
        let stall = CycleFacts::stall(bytecode, output.trace.final_pc()).unwrap();
        let row = &bytecode.rows()[stall.bytecode_index as usize];
        assert_eq!(row.variant, Some(Variant::SUCCESS));
        output.trace.facts.resize(cycles, stall);
    }
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    assert!(!statement.device.panic);
    // The PCS also opens the zero padding beyond the last loaded image word.
    let log_K_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(output.trace.log_T())).unwrap(),
        log_K_ram,
        output.trace.final_pc(),
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_captured_facts(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        output.trace.precompile_records,
        Some(&output.trace.gf_pairs),
    )
    .unwrap();
    Prepared {
        preprocessing,
        statement,
        witness,
    }
}

pub fn family_configuration(kind: u16) -> Configuration {
    Configuration::RV64I.with(if kind == 1 { Addon::Xgf128 } else { Addon::Zbc })
}

/// One live record, with no later read of either destination register.
pub fn single_record_words(kind: u16) -> Vec<u32> {
    vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(4, 0, 5),
        if kind == 1 {
            binary_word(0xb, 0x60, 0, 8, 2, 4)
        } else {
            binary_word(0x33, 5, 1, 8, 2, 4)
        },
        asm::jolt_success(),
    ]
}

/// A pair instruction at the last active cycle of an eight-cycle trace.
pub fn prepare_pair_at_trace_end(mode: ProgramMode) -> Prepared {
    let mut words = vec![asm::addi(0, 0, 0); 7];
    words.extend([binary_word(0xb, 0x60, 0, 8, 2, 4), asm::jolt_success()]);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    prepare_elf(&elf, family_configuration(1), mode, &[])
}
