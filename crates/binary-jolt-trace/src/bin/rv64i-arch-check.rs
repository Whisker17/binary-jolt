//! Checks an RV64I ELF's replayed cycle rows and final HTIF word.
#![forbid(unsafe_code)]

use std::{
    error::Error,
    io::{Error as IoError, ErrorKind},
    path::PathBuf,
    process::ExitCode,
};

use binary_jolt_arith::{Addon, Configuration, LaneWitness, TraceExponent, WORD_BYTES};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    commitment::transparent::TransparentBits, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use object::{File as ObjectFile, Object, ObjectSymbol};

struct Options {
    elf: PathBuf,
    decode: DecodeMode,
    configuration: Configuration,
}

impl Options {
    fn parse() -> Result<Self, IoError> {
        let mut decode = DecodeMode::DataHoles;
        let mut elf = None;
        let mut configuration = Configuration::RV64I;
        for argument in std::env::args_os().skip(1) {
            if argument == "--strict" {
                decode = DecodeMode::Strict;
            } else if argument == "--zicclsm" {
                configuration = configuration.with(Addon::Zicclsm);
            } else if argument.to_string_lossy().starts_with('-') || elf.is_some() {
                return Err(IoError::new(
                    ErrorKind::InvalidInput,
                    "usage: rv64i-arch-check [--strict] [--zicclsm] ELF",
                ));
            } else {
                elf = Some(PathBuf::from(argument));
            }
        }
        Ok(Self {
            elf: elf.ok_or_else(|| {
                IoError::new(
                    ErrorKind::InvalidInput,
                    "usage: rv64i-arch-check [--strict] [--zicclsm] ELF",
                )
            })?,
            decode,
            configuration,
        })
    }

    #[expect(clippy::print_stderr, reason = "the CLI reports trace statistics")]
    #[expect(
        non_snake_case,
        reason = "protocol dimensions follow mathematical notation"
    )]
    fn replay(&self, elf: &[u8]) -> Result<(BinaryJoltWitness, MemoryLayout), Box<dyn Error>> {
        let program = preprocess_with_configuration(
            elf,
            MemoryConfig {
                max_input_size: 0,
                max_output_size: 16,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 1 << 20,
                program_size: None,
            },
            self.decode,
            self.configuration,
        )?;
        let preprocessing: ProverPreprocessing<TransparentBits> = ProverPreprocessing::new(
            program.bytecode,
            program.image,
            MachineConfig::default(),
            (),
            program.entry_pc,
        )?;
        // The image is committed over a power-of-two word region; the RAM the
        // trace runs in and the RAM domain must both cover it, as in the
        // prover's real-program preparation.
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let memory_config = MemoryConfig {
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
            &memory_config,
            self.decode,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )?;
        let execution = output.trace;
        eprintln!(
            "unaligned_accesses={} slow_path_cycles={}",
            execution.unaligned_accesses, execution.slow_path_cycles
        );
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let log_K_ram = execution.log_K_ram.max((image_end - 1).bit_width() as u8);
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T()))?,
            log_K_ram,
            execution.final_pc(),
        )?;
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &execution.facts,
            preprocessing.initial_ram(&checked),
            &statement.device.memory_layout,
            &execution.ports,
            &execution.straddles,
            execution.precompile_records,
        )?;
        Ok((witness, statement.device.memory_layout))
    }

    #[expect(clippy::print_stderr, reason = "the CLI reports the failing HTIF word")]
    fn run(self) -> Result<bool, Box<dyn Error>> {
        let elf = std::fs::read(&self.elf)?;
        let object = ObjectFile::parse(elf.as_slice())?;
        let tohost = object
            .symbols()
            .find(|symbol| symbol.name().is_ok_and(|name| name == "tohost"))
            .ok_or_else(|| IoError::new(ErrorKind::InvalidData, "ELF has no tohost symbol"))?
            .address();
        let (witness, memory_layout) = self.replay(&elf)?;
        for (cycle, bits) in witness
            .bits()
            .iter()
            .take(witness.cycle_count())
            .enumerate()
        {
            let words = witness.cycle_words(cycle)?;
            let index = witness.layout().bytecode_index(bits) as usize;
            let row = witness.bytecode().rows().get(index).ok_or_else(|| {
                IoError::new(ErrorKind::InvalidData, "replayed bytecode index is absent")
            })?;
            let variant = row.variant.ok_or_else(|| {
                IoError::new(ErrorKind::InvalidData, "replayed bytecode row is invalid")
            })?;
            let base = words.base_words(variant.is_store(), witness.layout().inc(bits));
            witness.layout().check_one_hot(bits)?;
            LaneWitness::compute(witness.layout(), row, &base, bits)
                .lane_values()
                .check()?;
        }
        let index = memory_layout.remapped_word_address(tohost)?;
        if tohost % WORD_BYTES != 0 {
            return Err(IoError::new(ErrorKind::InvalidData, "tohost is not word aligned").into());
        }
        let value = witness
            .final_ram()
            .get(usize::try_from(index)?)
            .ok_or_else(|| {
                IoError::new(ErrorKind::InvalidData, "tohost is outside the replayed RAM")
            })?;
        if *value != 1 {
            eprintln!("HTIF failure: tohost at {tohost:#x} contains {value:#x}");
        }
        Ok(*value == 1)
    }
}

#[expect(clippy::print_stderr, reason = "the CLI reports errors before exiting")]
fn main() -> ExitCode {
    match Options::parse()
        .map_err(|error| Box::new(error) as Box<dyn Error>)
        .and_then(Options::run)
    {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("RV64I check failed: {error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the literal program must trace and replay"
)]
mod tests {
    use super::*;
    use jolt_riscv::JOLT_SUCCESS_WORD;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (a) the architecture checker replays a fused store before a native load
    #[test]
    fn checker_replays_a_fused_store_before_an_aligned_load() {
        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        // auipc x5, 1; addi x7, x0, 1; sd x7, 7(x5); ld x8, 0(x5).
        let elf = build_elf64(
            &[
                0x0000_1297,
                0x0010_0393,
                0x0072_b3a3,
                0x0002_b403,
                JOLT_SUCCESS_WORD,
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        let options = Options {
            elf: PathBuf::new(),
            decode: DecodeMode::Strict,
            configuration,
        };
        let (witness, _) = options.replay(&elf).unwrap();
        assert_eq!(witness.final_registers()[8], 0x0100_0000_0000_0000);
    }
}
