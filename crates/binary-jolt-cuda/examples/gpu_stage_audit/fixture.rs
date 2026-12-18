use std::error::Error;
use std::fmt::Debug;

use binary_jolt_arith::{Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::whir::WhirBits;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};

type Failure = Box<dyn Error>;

pub(super) struct Fixture {
    pub(super) statement: Statement,
    pub(super) preprocessing: ProverPreprocessing<WhirBits>,
    pub(super) witness: BinaryJoltWitness,
}

pub(super) fn fixture_memory() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65536,
        heap_size: 0x4000,
        program_size: None,
    }
}

pub(super) struct TracedElf {
    pub(super) statement: Statement,
    pub(super) preprocessing: ProverPreprocessing<WhirBits>,
    pub(super) trace: Execution,
    pub(super) log_k_ram: u8,
}

pub(super) fn trace_elf(
    elf: &[u8],
    configuration: Configuration,
    log_t: u8,
) -> Result<TracedElf, Failure> {
    let init_mem = fixture_memory();
    let program = preprocess_with_configuration(elf, init_mem, DecodeMode::Strict, configuration)
        .map_err(debug)?;
    let row = if configuration == Configuration::RV64I.with(Addon::M) && log_t > 20 {
        rows::benchmark(configuration, 2)
    } else {
        rows::fixture(configuration, 2)
    }
    .map_err(debug)?;
    let admission =
        Admission::admit(DescriptorPolicy::experimental(), &row.encode()).map_err(debug)?;
    let machine = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        machine,
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )
    .map_err(debug)?;
    let meta = preprocessing.verifier().program().metadata();
    let image_end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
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
    let output = trace_adapt(
        elf,
        &[],
        &memory,
        DecodeMode::Strict,
        preprocessing.statics().bytecode.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .map_err(debug)?;
    if output.device.panic {
        return Err("fixture guest panicked".into());
    }
    let unpadded = output.trace.log_T();
    if log_t < unpadded {
        return Err(format!("requested log_t {} < unpadded {}", log_t, unpadded).into());
    }
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    Ok(TracedElf {
        statement,
        preprocessing,
        trace: output.trace,
        log_k_ram,
    })
}

pub(super) fn prepare_elf(
    elf: &[u8],
    configuration: Configuration,
    log_t: u8,
) -> Result<(Fixture, u8), Failure> {
    let TracedElf {
        statement,
        preprocessing,
        mut trace,
        log_k_ram,
    } = trace_elf(elf, configuration, log_t)?;
    let unpadded = trace.log_T();
    let final_pc = trace.final_pc();
    if log_t > unpadded {
        let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc)
            .ok_or("cannot construct stall fact")?;
        trace.facts.resize(1_usize << log_t, stall);
    }
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t)).map_err(debug)?,
        log_k_ram,
        final_pc,
    )
    .map_err(debug)?;
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &trace.ports,
        &trace.straddles,
        trace.precompile_records,
    )
    .map_err(debug)?;
    Ok((
        Fixture {
            statement,
            preprocessing,
            witness,
        },
        unpadded,
    ))
}

fn debug(error: impl Debug) -> Failure {
    format!("{error:?}").into()
}
