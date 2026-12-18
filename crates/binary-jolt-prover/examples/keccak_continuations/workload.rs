use crate::asm;
use binary_jolt_arith::{Addon, Configuration, CycleFacts, KeccakCall, TraceExponent};
use binary_jolt_isa::{DecodeMode, PortCycle, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    continuation::{chunk_execution_with_ports, ChunkWitnesses},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::{
    admission::Admission,
    program::{MachineConfig, ProgramMode},
    statement::Statement,
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use std::{error::Error, result::Result as StdResult};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub const K5: &[u8] = include_bytes!("../../../binary-jolt-trace/tests/fixtures/keccak.elf");
pub const HASH: &[u8] = include_bytes!("../../../binary-jolt-trace/tests/fixtures/keccak-hash.elf");
pub type Result<T> = StdResult<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
pub enum Size {
    Smoke,
    Heavy,
}

impl Size {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "smoke" => Ok(Self::Smoke),
            "heavy" => Ok(Self::Heavy),
            _ => Err("workload must be smoke or heavy".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Heavy => "heavy",
        }
    }

    fn geometry(self) -> (usize, u8) {
        match self {
            Self::Smoke => (64, 6),
            Self::Heavy => (4096, 12),
        }
    }

    pub fn calls(self) -> usize {
        self.geometry().0
    }

    pub(super) fn log_t(self) -> u8 {
        self.geometry().1
    }
}

pub struct Workload {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub log_t: TraceExponent,
    pub statement: Statement,
    pub facts: Vec<CycleFacts>,
    pub ports: Vec<PortCycle>,
}

/// The Keccak configurations included in the mock-device refusal census.
pub fn configurations() -> Vec<Configuration> {
    Configuration::ALL
        .into_iter()
        .filter(|c| c.xkeccak() && !c.zbc() && !c.m())
        .collect()
}

impl Workload {
    pub fn trace(
        elf: &[u8],
        input: &[u8],
        configuration: Configuration,
        mode: ProgramMode,
        log_t: u8,
    ) -> Result<Self> {
        let mut program =
            preprocess_with_configuration(elf, Self::memory(), DecodeMode::Strict, configuration)?;
        program.bytecode = program.bytecode.with_continuations()?;
        let machine = MachineConfig {
            program: mode,
            ..MachineConfig::default()
        };
        let admission = Admission::chunk_fixture::<WhirBits>(configuration, mode);
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            program.bytecode,
            program.image,
            machine,
            (),
            &admission,
            program.entry_pc,
        )?;
        let metadata = preprocessing.verifier().program().metadata();
        let aperture_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(
                program
                    .memory_config
                    .program_size
                    .unwrap_or(0)
                    .max(8 * (aperture_end - ram_start)),
            ),
            ..program.memory_config
        };
        let mut output = trace_adapt(
            elf,
            input,
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )?;
        if output.device.panic {
            return Err("guest panicked".into());
        }
        let last = *output.trace.facts.last().ok_or("empty trace")?;
        let terminal = output
            .trace
            .facts
            .iter()
            .rposition(|fact| fact.bytecode_index != last.bytecode_index)
            .map_or(0, |cycle| cycle + 1);
        output.trace.facts.truncate(terminal + 1);
        Ok(Self {
            preprocessing,
            log_t: TraceExponent::try_from(u64::from(log_t))?,
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            facts: output.trace.facts,
            ports: output.trace.ports,
        })
    }

    pub fn compiled(
        elf: &[u8],
        input: u64,
        configuration: Configuration,
        mode: ProgramMode,
    ) -> Result<Self> {
        let mut workload = Self::trace(elf, &input.to_le_bytes(), configuration, mode, 6)?;
        workload.log_t = TraceExponent::try_from(u64::from(
            workload
                .facts
                .len()
                .next_power_of_two()
                .ilog2()
                .saturating_sub(2)
                .max(6) as u8,
        ))?;
        Ok(workload)
    }

    pub fn literal(
        start: usize,
        flavour: KeccakCall,
        configuration: Configuration,
        mode: ProgramMode,
    ) -> Result<Self> {
        Self::literal_at(start, flavour, configuration, mode, 6)
    }

    /// [`Self::literal`] with chunks of `2^log_t` cycles.
    pub fn literal_at(
        start: usize,
        flavour: KeccakCall,
        configuration: Configuration,
        mode: ProgramMode,
        log_t: u8,
    ) -> Result<Self> {
        let mut words = Self::preamble();
        words.resize(start, asm::addi(0, 0, 0));
        words.push(flavour.word());
        words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 70));
        words.push(asm::jolt_success());
        Self::trace(
            &build_elf64(&words, &[], StrtabOrder::GnuLd),
            &[],
            configuration,
            mode,
            log_t,
        )
    }

    pub fn many_calls(mode: ProgramMode, size: Size) -> Result<Self> {
        Self::trace(
            &Self::many_calls_guest(size)?,
            &[],
            Configuration::RV64I
                .with(Addon::Zicclsm)
                .with(Addon::Xkeccak),
            mode,
            size.log_t(),
        )
    }

    pub fn many_calls_guest(size: Size) -> Result<Vec<u8>> {
        Self::repeated_calls_guest(size, &[])
    }

    pub(super) fn repeated_calls_guest(size: Size, before_call: &[u32]) -> Result<Vec<u8>> {
        let mut words = Self::preamble();
        let calls = i32::try_from(size.calls())?;
        if calls < 2048 {
            words.push(asm::addi(13, 0, calls));
        } else {
            let upper = (calls + 0x800) >> 12;
            words.push(asm::lui(13, upper));
            let lower = calls - (upper << 12);
            if lower != 0 {
                words.push(asm::addi(13, 13, lower));
            }
        }
        words.extend_from_slice(before_call);
        // Seven rows per call leave room for the setup and halt in the eighth chunk.
        let padding = [asm::addi(0, 0, 0); 4];
        words.extend(padding);
        let back =
            -(INSTRUCTION_BYTES as i32) * i32::try_from(before_call.len() + padding.len() + 2)?;
        words.extend([
            KeccakCall::KeccakF.word(),
            asm::addi(13, 13, -1),
            asm::bne(13, 0, back),
        ]);
        words.push(asm::jolt_success());
        words.resize(256, asm::addi(0, 0, 0));
        Ok(build_elf64(&words, &[], StrtabOrder::GnuLd))
    }

    pub fn validate_size(&self, size: Size) -> Result<usize> {
        let chunks = self.chunks()?.chunks.len();
        if chunks != 8 || self.ports.len() != size.calls() {
            return Err(format!("{} workload needs eight chunks and exactly {} calls; found {chunks} chunks and {} calls", size.name(), size.calls(), self.ports.len()).into());
        }
        Ok(chunks)
    }

    pub fn chunks(&self) -> Result<ChunkWitnesses> {
        Ok(chunk_execution_with_ports(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            &self.facts,
            &self.ports,
            None,
            &self.preprocessing.registered_parameters()?,
        )?)
    }

    fn memory() -> MemoryConfig {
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

    fn preamble() -> Vec<u32> {
        let mut words = Vec::new();
        Self::address(&mut words, 10, RAM_START_ADDRESS + 0x2000);
        words.extend([asm::addi(11, 10, 256), asm::addi(12, 10, 512)]);
        words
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
}
