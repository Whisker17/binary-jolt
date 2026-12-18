use super::{asm, binary_multiply, real_programs, BenchError, Run};
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    commitment::BitsCommitmentProver, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::{
    admission::Admission,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use real_programs::{PreparationEvent, Prepared};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// The K2 singleton shape: one MULW and one KeccakF of the all-zero state.
/// Only the ordinary integer loop grows with `iterations`.
pub(super) fn run(iterations: u32) -> Result<Run, BenchError> {
    if iterations == 0 {
        return Err("Keccak mix requires positive iterations".into());
    }
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
    let mut words = binary_multiply::guest_words(configuration);
    words.truncate(words.len() - 3);
    words.push(binary_multiply::binary_word(0x3b, 1, 0, 25, 2, 4));
    words.extend([
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
    ]);
    for lane in 0..25 {
        words.push(asm::sd(10, 0, lane * 8));
    }
    words.extend([0xc200_000b, asm::ld(8, 10, 0), asm::add(25, 25, 8)]);
    // Construct the loop bound from unsigned bytes, including u32's upper half.
    words.push(asm::addi(9, 0, 0));
    for byte in iterations.to_be_bytes() {
        words.extend([asm::slli(9, 9, 8), asm::addi(9, 9, i32::from(byte))]);
    }
    words.extend([
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -(INSTRUCTION_BYTES as i32)),
        asm::sd(20, 25, -16),
        asm::jolt_success(),
    ]);
    Ok(Run {
        elf: build_elf64(&words, &[], StrtabOrder::GnuLd),
        config: MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 4096,
            heap_size: 0x4000,
            program_size: None,
        },
        input: Vec::new(),
        output: Some(0xf125_8f79_40e1_ddf6u64.to_le_bytes().to_vec()),
    })
}

/// Xkeccak needs the chunked tracer. The ordinary observer also executes a
/// standalone RV64IM diagnostic trace, which cannot decode the Keccak opcode.
#[expect(
    clippy::too_many_arguments,
    non_snake_case,
    reason = "matches the observed benchmark preparation API and protocol dimensions"
)]
pub(super) fn prepare<S: BitsCommitmentProver>(
    elf: &[u8],
    config: MemoryConfig,
    decode: DecodeMode,
    configuration: Configuration,
    inputs: &[u8],
    mode: ProgramMode,
    scheme: S::ProverSetup,
    verifier_setup: S::VerifierSetup,
    mut observe: impl FnMut(PreparationEvent<'_>),
    admission: &Admission,
) -> Result<Prepared<S>, BenchError>
where
    S::VerifierSetup: Clone,
{
    if !configuration.xkeccak() {
        return real_programs::prepare_observed::<S>(
            elf,
            config,
            decode,
            configuration,
            inputs,
            mode,
            scheme,
            verifier_setup,
            observe,
            admission,
        );
    }
    observe(PreparationEvent::Preprocess);
    let program = preprocess_with_configuration(elf, config, decode, configuration)?;
    let machine = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<S>::admitted(
        program.bytecode,
        program.image,
        machine,
        scheme,
        admission,
        program.entry_pc,
    )?;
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
    observe(PreparationEvent::Trace);
    observe(PreparationEvent::Adapt);
    observe(PreparationEvent::TraceAdapt);
    let output = trace_adapt(
        elf,
        inputs,
        &memory,
        decode,
        preprocessing.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )?;
    let execution = output.trace;
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    observe(PreparationEvent::Construct);
    let log_K_ram = execution.log_K_ram.max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T()))?,
        log_K_ram,
        execution.final_pc(),
    )?;
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &execution.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &execution.ports,
        &execution.straddles,
        execution.precompile_records,
    )?;
    observe(PreparationEvent::Complete);
    Ok(Prepared {
        preprocessing,
        statement,
        witness,
        cycles: output.dimensions.trace_length,
        unaligned_accesses: execution.unaligned_accesses,
        slow_path_cycles: execution.slow_path_cycles,
    })
}
