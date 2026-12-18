//! Reusable ELF/input preparation for the production SourceTracerBackend cell.
#![expect(non_snake_case, reason = "geometry names follow the protocol")]

use binary_jolt_arith::{CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
#[cfg(all(feature = "trace-timing", feature = "test-utils"))]
use binary_jolt_kernels::source::layout::TraceLayout;
#[cfg(all(feature = "trace-timing", feature = "test-utils"))]
use binary_jolt_prover::plane::WitnessTraceRef;
use binary_jolt_prover::{
    error::BinaryJoltProverError,
    plane::{BinaryJoltWitness, IncrementalReplay, IncrementalReplayError},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::{
    preprocess, trace_adapt, trace_adapt_into, AdapterError, Execution, ExecutionSummary,
    FactEmissionError, IncrementalError, Program,
};
#[cfg(feature = "trace-timing")]
use binary_jolt_tracer::{measure_source, SourceMeasurements};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    statement::{CheckedInputs, Statement},
    whir::verify::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_kernels::KernelError;
use jolt_program::execution::TraceOutput;
use jolt_prover::ProverError;
use std::error::Error;
#[cfg(feature = "trace-timing")]
use std::{
    mem::size_of,
    sync::{Mutex, PoisonError},
    time::Instant,
};

use super::asm;

/// Static preparation only; each trace method starts a fresh emulator. The live
/// loop reads/writes the highest admitted RAM word and publishes its result and
/// termination through the ordinary JoltDevice ports.
pub struct ProductionWorkload {
    pub elf: Vec<u8>,
    pub inputs: Vec<u8>,
    pub program: Program,
    pub log_T: u8,
    pub log_K_ram: u8,
    pub source_rows: usize,
    pub expected_output: u64,
    /// Byte offset of the `jolt.success` halt from the entry PC.
    halt_offset: u64,
    #[cfg(feature = "trace-timing")]
    pub measurement: Mutex<ProductionMeasurement>,
}

#[cfg(feature = "trace-timing")]
#[derive(Clone, Debug, Default)]
pub struct ProductionMeasurement {
    pub source: SourceMeasurements,
    pub adapter_replay_done: Option<Instant>,
    pub adaptation_rows: u64,
    pub fact_bytes_produced: u64,
    pub replay_rows: u64,
    pub canonical_bytes_produced: u64,
}

impl ProductionWorkload {
    pub fn new(log_T: u8, log_K: u8, input: u64) -> Result<Self, Box<dyn Error>> {
        if !(7..=25).contains(&log_T) || !(6..=20).contains(&log_K) {
            return Err(
                "production workload requires T exponents 7..25 and K exponents 6..20".into(),
            );
        }
        let cycles = 1_usize << log_T;
        let program_rows = 1_usize << log_K;
        let repeats = (cycles - 17) / 5;
        let mut words = Vec::new();
        let entry = RAM_START_ADDRESS;
        let lowest = entry - 32;
        Self::address(&mut words, 5, lowest + 8 * (program_rows as u64 - 1));
        let counter = i32::try_from(repeats)?;
        let high = (counter + 2048) >> 12;
        words.extend([asm::lui(6, high), asm::addi(6, 6, counter - (high << 12))]);
        Self::address(&mut words, 7, entry - 32);
        words.extend([asm::ld(8, 7, 0), asm::sd(5, 8, 0)]);
        words.extend([
            asm::ld(8, 5, 0),
            asm::addi(8, 8, 1),
            asm::sd(5, 8, 0),
            asm::addi(6, 6, -1),
            asm::bne(6, 0, -4 * INSTRUCTION_BYTES as i32),
        ]);
        Self::address(&mut words, 7, entry - 24);
        words.push(asm::sd(7, 8, 0));
        let halt_offset = INSTRUCTION_BYTES * words.len() as u64;
        words.push(asm::jolt_success());
        words.resize(program_rows, asm::addi(0, 0, 0));
        let elf = Self::elf(&words);
        let config = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 8 * program_rows as u64,
            program_size: None,
        };
        let program = preprocess(&elf, config, DecodeMode::Strict)?;
        Ok(Self {
            elf,
            inputs: input.to_le_bytes().to_vec(),
            program,
            log_T,
            log_K_ram: log_K,
            source_rows: 17 + 5 * repeats,
            expected_output: input.wrapping_add(repeats as u64),
            halt_offset,
            #[cfg(feature = "trace-timing")]
            measurement: Mutex::new(ProductionMeasurement::default()),
        })
    }

    /// The PC of the workload's `jolt.success` halt, where its trace ends.
    pub fn final_pc(&self) -> u64 {
        self.program.entry_pc + self.halt_offset
    }

    pub fn statement(&self) -> Result<Statement, AdapterError> {
        Ok(Statement {
            continuation: None,
            device: JoltDevice {
                inputs: self.inputs.clone(),
                outputs: self.expected_output.to_le_bytes().to_vec(),
                memory_layout: MemoryLayout::try_new(&self.program.memory_config)?,
                ..JoltDevice::default()
            },
        })
    }

    pub fn witness_materialized(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        on_start: impl FnOnce(),
        on_sealed: impl FnOnce(),
    ) -> Result<(BinaryJoltWitness, Statement), BinaryJoltProverError> {
        on_start();
        let output = self.materialized().map_err(Self::backend_error)?;
        let statement = self.statement().map_err(Self::backend_error)?;
        if output.device != statement.device {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        if output.trace.facts.len() != 1_usize << self.log_T
            || output.trace.log_K_ram != self.log_K_ram
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(self.log_T))
                .map_err(BinaryJoltVerifierError::from)?,
            self.log_K_ram,
            output.trace.final_pc(),
        )?;
        on_sealed();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &output.trace.facts,
            preprocessing.initial_ram(&checked),
        )?;
        witness.check_outputs(&checked)?;
        #[cfg(all(feature = "trace-timing", feature = "test-utils"))]
        self.record_witness(&witness);
        Ok((witness, statement))
    }

    pub fn witness_incremental<E: Error + Send + Sync + 'static>(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, [u64; 4]) -> Result<(), E> + ?Sized),
        on_start: impl FnOnce(),
        on_sealed: impl FnOnce(),
    ) -> Result<(BinaryJoltWitness, Statement), BinaryJoltProverError> {
        let statement = self.statement().map_err(Self::backend_error)?;
        let final_pc = self.final_pc();
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(self.log_T))
                .map_err(BinaryJoltVerifierError::from)?,
            self.log_K_ram,
            final_pc,
        )?;
        let mut replay = IncrementalReplay::new(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            preprocessing.initial_ram(&checked),
            usize::from(self.log_T),
        )?;
        on_start();
        let output = self
            .incremental(|fact| {
                replay.push(fact, emit).map_err(|error| match error {
                    IncrementalReplayError::Replay(_) => FactEmissionError::Semantic(error),
                    _ => FactEmissionError::Destination(error),
                })
            })
            .map_err(Self::backend_error)?;
        if output.trace.source_rows != self.source_rows
            || output.trace.padded_rows != 1_usize << self.log_T
            || output.trace.log_K_ram != self.log_K_ram
            || output.trace.final_pc != final_pc
            || output.device != statement.device
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let witness = replay.finish(final_pc, emit).map_err(Self::backend_error)?;
        witness.check_outputs(&checked)?;
        #[cfg(all(feature = "trace-timing", feature = "test-utils"))]
        self.record_witness(&witness);
        on_sealed();
        Ok((witness, statement))
    }

    fn backend_error(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
        BinaryJoltProverError::from(ProverError::from(KernelError::backend(error)))
    }

    pub fn materialized(&self) -> Result<TraceOutput<Execution>, AdapterError> {
        let run = || {
            trace_adapt(
                &self.elf,
                &self.inputs,
                &self.program.memory_config,
                DecodeMode::Strict,
                &self.program.bytecode,
                &self.program.image,
                self.program.entry_pc,
            )
        };
        #[cfg(feature = "trace-timing")]
        {
            let (result, source) = measure_source(run);
            let mut measurement = self
                .measurement
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *measurement = ProductionMeasurement {
                source,
                ..ProductionMeasurement::default()
            };
            if let Ok(output) = &result {
                measurement.adaptation_rows = output.trace.facts.len() as u64;
                measurement.fact_bytes_produced =
                    (output.trace.facts.len() * size_of::<CycleFacts>()) as u64;
            }
            result
        }
        #[cfg(not(feature = "trace-timing"))]
        run()
    }

    pub fn incremental<E: Error + Send + Sync + 'static>(
        &self,
        mut emit: impl FnMut(CycleFacts) -> Result<(), FactEmissionError<E>>,
    ) -> Result<TraceOutput<ExecutionSummary>, IncrementalError<E>> {
        #[cfg(feature = "trace-timing")]
        let mut adaptation_rows = 0_u64;
        let run = || {
            trace_adapt_into(
                &self.elf,
                &self.inputs,
                &self.program.memory_config,
                DecodeMode::Strict,
                &self.program.bytecode,
                &self.program.image,
                self.program.entry_pc,
                |fact| {
                    #[cfg(feature = "trace-timing")]
                    {
                        adaptation_rows += 1;
                    }
                    emit(fact)
                },
            )
        };
        #[cfg(feature = "trace-timing")]
        {
            let (result, source) = measure_source(run);
            *self
                .measurement
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = ProductionMeasurement {
                source,
                adaptation_rows,
                fact_bytes_produced: adaptation_rows * size_of::<CycleFacts>() as u64,
                ..ProductionMeasurement::default()
            };
            result
        }
        #[cfg(not(feature = "trace-timing"))]
        {
            let mut run = run;
            run()
        }
    }

    #[cfg(all(feature = "trace-timing", feature = "test-utils"))]
    fn record_witness(&self, witness: &BinaryJoltWitness) {
        let mut measurement = self
            .measurement
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        measurement.adapter_replay_done =
            measurement.source.source_call_done.map(|_| Instant::now());
        measurement.replay_rows = witness.cycle_count() as u64;
        let digit_bytes = match witness.trace() {
            WitnessTraceRef::Narrow(_) => size_of::<u64>(),
            WitnessTraceRef::Wide(_) => size_of::<u128>(),
        };
        measurement.canonical_bytes_produced =
            (witness.cycle_count() * (TraceLayout::TRACE_WORDS * size_of::<u64>() + digit_bytes)
                + std::mem::size_of_val(witness.bits().as_ref())) as u64;
    }

    fn address(words: &mut Vec<u32>, register: u8, address: u64) {
        let upper = (address + 0x800) & !0xfff;
        words.extend([
            asm::lui(register, (upper as u32 as i32) >> 12),
            asm::slli(register, register, 32),
            asm::srli(register, register, 32),
            asm::addi(register, register, (address as i64 - upper as i64) as i32),
        ]);
    }

    /// ELF64 gABI header and section layout; no symbols or program headers are
    /// needed by the production image decoder for this ordinary executable text.
    fn elf(words: &[u32]) -> Vec<u8> {
        let text_size = words.len() * INSTRUCTION_BYTES as usize;
        let names = b"\0.text\0.shstrtab\0";
        let names_offset = 64 + text_size;
        let headers_offset = (names_offset + names.len()).div_ceil(8) * 8;
        let mut elf = Vec::new();
        elf.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        elf.extend_from_slice(&2_u16.to_le_bytes());
        elf.extend_from_slice(&0xf3_u16.to_le_bytes());
        elf.extend_from_slice(&1_u32.to_le_bytes());
        elf.extend_from_slice(&RAM_START_ADDRESS.to_le_bytes());
        elf.extend_from_slice(&0_u64.to_le_bytes());
        elf.extend_from_slice(&(headers_offset as u64).to_le_bytes());
        elf.extend_from_slice(&0_u32.to_le_bytes());
        for field in [64_u16, 56, 0, 64, 3, 2] {
            elf.extend_from_slice(&field.to_le_bytes());
        }
        for word in words {
            elf.extend_from_slice(&word.to_le_bytes());
        }
        elf.extend_from_slice(names);
        elf.resize(headers_offset, 0);
        elf.extend_from_slice(&[0; 64]);
        for (name, kind, flags, address, offset, size, alignment) in [
            (
                1_u32,
                1_u32,
                6_u64,
                RAM_START_ADDRESS,
                64_u64,
                text_size as u64,
                4_u64,
            ),
            (7, 3, 0, 0, names_offset as u64, names.len() as u64, 1),
        ] {
            elf.extend_from_slice(&name.to_le_bytes());
            elf.extend_from_slice(&kind.to_le_bytes());
            for field in [flags, address, offset, size] {
                elf.extend_from_slice(&field.to_le_bytes());
            }
            elf.extend_from_slice(&0_u32.to_le_bytes());
            elf.extend_from_slice(&0_u32.to_le_bytes());
            elf.extend_from_slice(&alignment.to_le_bytes());
            elf.extend_from_slice(&0_u64.to_le_bytes());
        }
        elf
    }
}
