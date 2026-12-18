use binary_jolt_arith::{Bytecode, Configuration, TraceExponent};
use binary_jolt_isa::{DecodeMode, SourceTraceRow};
use binary_jolt_prover::{
    commitment::BitsCommitmentProver, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{adapt, preprocess_with_configuration, trace, trace_adapt};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::{JoltProgram, TraceInputs};
use std::error::Error;

pub struct Guest {
    pub name: &'static str,
    pub elf: &'static [u8],
    pub input: u64,
    pub output: u64,
}

pub const GUESTS: [Guest; 3] = [
    Guest {
        name: "input-loop",
        elf: include_bytes!("../fixtures/real/input-loop.elf"),
        input: 7,
        output: 21,
    },
    Guest {
        name: "byte-checksum",
        elf: include_bytes!("../fixtures/real/byte-checksum.elf"),
        input: 0,
        output: 2016,
    },
    Guest {
        name: "recursion",
        elf: include_bytes!("../fixtures/real/recursion.elf"),
        input: 6,
        output: 22,
    },
];

pub struct Prepared<S: BitsCommitmentProver> {
    pub preprocessing: ProverPreprocessing<S>,
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
    pub cycles: usize,
    /// `Execution::unaligned_accesses` of the witness trace.
    pub unaligned_accesses: u64,
    /// `Execution::slow_path_cycles` of the witness trace.
    pub slow_path_cycles: u64,
}

impl Guest {
    pub fn prepare<S: BitsCommitmentProver>(
        &self,
        mode: ProgramMode,
        scheme: S::ProverSetup,
        _verifier_setup: S::VerifierSetup,
        admission: &Admission,
    ) -> Result<Prepared<S>, Box<dyn Error + Send + Sync>>
    where
        S::VerifierSetup: Clone,
    {
        let prepared = prepare::<S>(
            self.elf,
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::Strict,
            &self.input.to_le_bytes(),
            mode,
            scheme,
            _verifier_setup,
            admission,
        )?;
        assert!(!prepared.statement.device.panic, "{}", self.name);
        assert_eq!(
            prepared.statement.device.outputs,
            self.output.to_le_bytes(),
            "{}",
            self.name
        );
        Ok(prepared)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the admission joins the plain preparation inputs"
)]
pub fn prepare<S: BitsCommitmentProver>(
    elf: &[u8],
    config: MemoryConfig,
    decode: DecodeMode,
    inputs: &[u8],
    mode: ProgramMode,
    scheme: S::ProverSetup,
    _verifier_setup: S::VerifierSetup,
    admission: &Admission,
) -> Result<Prepared<S>, Box<dyn Error + Send + Sync>>
where
    S::VerifierSetup: Clone,
{
    prepare_with(
        elf,
        config,
        decode,
        Configuration::RV64I,
        inputs,
        mode,
        scheme,
        None,
        admission,
    )
}

/// Preparation phases in order. `Trace` through `Adapted` bracket the
/// standalone trace, adaptation and statement assembly, which only an observed
/// preparation runs and whose outputs it drops before `TraceAdapt`; the witness
/// comes from the chunked `trace_adapt` that follows.
pub enum PreparationEvent<'a> {
    Preprocess,
    Trace,
    Rows {
        bytecode: &'a Bytecode,
        rows: &'a [SourceTraceRow],
    },
    Adapt,
    Adapted,
    TraceAdapt,
    Construct,
    Complete,
}

#[expect(
    clippy::too_many_arguments,
    reason = "the observed preparation adds the observer and the admission to the plain inputs"
)]
pub fn prepare_observed<S: BitsCommitmentProver>(
    elf: &[u8],
    config: MemoryConfig,
    decode: DecodeMode,
    configuration: Configuration,
    inputs: &[u8],
    mode: ProgramMode,
    scheme: S::ProverSetup,
    _verifier_setup: S::VerifierSetup,
    mut observe: impl FnMut(PreparationEvent<'_>),
    admission: &Admission,
) -> Result<Prepared<S>, Box<dyn Error + Send + Sync>>
where
    S::VerifierSetup: Clone,
{
    prepare_with(
        elf,
        config,
        decode,
        configuration,
        inputs,
        mode,
        scheme,
        Some(&mut observe),
        admission,
    )
}

#[expect(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "protocol dimensions follow mathematical notation; the observer is optional"
)]
pub(crate) fn prepare_with<S: BitsCommitmentProver>(
    elf: &[u8],
    config: MemoryConfig,
    decode: DecodeMode,
    configuration: Configuration,
    inputs: &[u8],
    mode: ProgramMode,
    scheme: S::ProverSetup,
    mut observe: Option<&mut dyn FnMut(PreparationEvent<'_>)>,
    admission: &Admission,
) -> Result<Prepared<S>, Box<dyn Error + Send + Sync>>
where
    S::VerifierSetup: Clone,
{
    let standalone = observe.is_some();
    let mut emit = |event: PreparationEvent<'_>| {
        if let Some(observe) = observe.as_mut() {
            observe(event);
        }
    };
    emit(PreparationEvent::Preprocess);
    let program = preprocess_with_configuration(elf, config, decode, configuration)?;
    let machine = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let verifier = ProverPreprocessing::<S>::admitted(
        program.bytecode,
        program.image,
        machine,
        scheme,
        admission,
        program.entry_pc,
    )?;
    let metadata = verifier.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    let image_bytes = 8 * (image_end - ram_start);
    let memory_config = MemoryConfig {
        program_size: Some(
            program
                .memory_config
                .program_size
                .unwrap_or(0)
                .max(image_bytes),
        ),
        ..program.memory_config
    };
    if standalone {
        emit(PreparationEvent::Trace);
        let (output, second_words) = if configuration.m() {
            let profile = configuration.source_profile();
            let source = JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), profile.base_isa());
            SourceTracerBackend::with_row_capacity(1 << 23)
                .with_decode_mode(decode)
                .with_profile(profile)
                .with_misaligned_accesses(true)
                .trace_with_second_words(
                    &source,
                    TraceInputs::new(inputs.to_vec(), Vec::new(), Vec::new(), memory_config),
                )?
        } else {
            trace(elf, inputs, &memory_config, decode)?
        };
        emit(PreparationEvent::Rows {
            bytecode: verifier.bytecode(),
            rows: output.trace.as_slice(),
        });
        emit(PreparationEvent::Adapt);
        let execution = adapt(
            verifier.bytecode(),
            &verifier.image(),
            &output.device.memory_layout,
            program.entry_pc,
            output.trace.as_slice(),
            &second_words,
        )?;
        let _ = TraceExponent::try_from(u64::from(execution.log_T()))?;
        emit(PreparationEvent::Adapted);
    }
    emit(PreparationEvent::TraceAdapt);
    let output = trace_adapt(
        elf,
        inputs,
        &memory_config,
        decode,
        verifier.bytecode(),
        &verifier.image(),
        program.entry_pc,
    )?;
    let execution = output.trace;
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    emit(PreparationEvent::Construct);
    let log_K_ram = execution.log_K_ram.max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &verifier,
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T()))?,
        log_K_ram,
        execution.final_pc(),
    )?;
    let witness = BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        verifier.shared_bytecode().clone(),
        &execution.facts,
        verifier.initial_ram(&checked),
    )?;
    emit(PreparationEvent::Complete);
    Ok(Prepared {
        preprocessing: verifier,
        statement,
        witness,
        cycles: output.dimensions.trace_length,
        unaligned_accesses: execution.unaligned_accesses,
        slow_path_cycles: execution.slow_path_cycles,
    })
}
