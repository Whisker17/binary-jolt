use binary_jolt_arith::bytecode::ImageBytecodeError;

use binary_jolt_arith::{Bytecode, Configuration};
use binary_jolt_isa::{admit_advice_elf, decode_elf_with_mode, DecodeMode, ImageWords};
use common::protected_words::ProtectedWords;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};

use crate::AdapterError;

/// Decoded bytecode and nonzero image words, with the ELF entry and a memory
/// configuration whose program size covers the loaded image exactly.
#[derive(Debug)]
pub struct Program {
    pub bytecode: Bytecode,
    pub image: Vec<(u64, u64)>,
    pub entry_pc: u64,
    pub memory_config: MemoryConfig,
}

/// Decodes under RV64I in the requested mode and checks that every decoded
/// instruction has a valid bytecode row. Image bytes are folded in input order,
/// later bytes replacing earlier ones; nonzero little-endian words are sorted
/// by their index relative to the canonical memory layout's lowest address.
pub fn preprocess(
    elf: &[u8],
    memory_config: MemoryConfig,
    decode: DecodeMode,
) -> Result<Program, AdapterError> {
    preprocess_with_configuration(elf, memory_config, decode, Configuration::RV64I)
}

/// Uses the selected row configuration, decoding under its profile: RV64I,
/// with the selected `m`, `zbc` and `xgf128` extensions.
pub fn preprocess_with_configuration(
    elf: &[u8],
    mut memory_config: MemoryConfig,
    decode: DecodeMode,
    configuration: Configuration,
) -> Result<Program, AdapterError> {
    let decoded = decode_elf_with_mode(elf, &configuration.source_profile(), decode)?;
    memory_config.program_size = Some(decoded.program_end - RAM_START_ADDRESS);
    let memory = MemoryLayout::try_new(&memory_config)?;
    let lowest = memory.get_lowest_address();
    let bytecode = Bytecode::preprocess_image(&decoded.instructions, lowest, configuration)
        .map_err(|error| match error {
            ImageBytecodeError::Layout(error) => AdapterError::Layout(error),
            ImageBytecodeError::Bytecode(error) => AdapterError::Bytecode(error),
            ImageBytecodeError::InvalidSourceRow { index, pc } => {
                AdapterError::InvalidBytecodeRow { index, pc }
            }
        })?;
    let image = ImageWords::image_words(&decoded, lowest)?;
    Ok(Program {
        bytecode,
        image,
        entry_pc: decoded.entry_address,
        memory_config,
    })
}

impl Program {
    /// Admits writable sections under the advice protocol's source-code hull.
    /// Advice-free preprocessing retains its original ELF admission policy.
    pub fn admit_advice_elf(&self, elf: &[u8]) -> Result<ProtectedWords, AdapterError> {
        let memory = MemoryLayout::try_new(&self.memory_config)?;
        Ok(admit_advice_elf(
            elf,
            &memory,
            self.bytecode.pc_base(),
            self.bytecode.extent(),
        )?)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal format fixtures must succeed")]
mod tests {
    use super::*;
    use jolt_program::image::{decode::decode_instruction, Rv64ProgramImage};
    use jolt_riscv::{SourceInstructionKind as Kind, RV64IMAC_JOLT};

    #[test]
    fn image_fold_replaces_bytes_omits_zero_words_and_crosses_boundaries() {
        assert_eq!(
            ImageWords::image_words(
                &Rv64ProgramImage {
                    memory_init: vec![(8, 7), (8, 0), (17, 9), (7, 0xaa), (8, 0xbb), (17, 0)],
                    ..Rv64ProgramImage::default()
                },
                0,
            )
            .unwrap(),
            vec![(0, 0xaa00_0000_0000_0000), (1, 0xbb)]
        );
    }

    #[test]
    fn unsupported_decoded_kind_is_rejected_by_validity_stage() {
        let valid =
            decode_instruction(0x0000_0013, RAM_START_ADDRESS - 4, false, RV64IMAC_JOLT).unwrap();
        let instruction =
            decode_instruction(0x1000_a1af, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        assert_eq!(instruction.kind(), Kind::LRW);
        let instructions = [valid, instruction];
        assert!(matches!(
            Bytecode::preprocess_image(&instructions, 0, Configuration::RV64I),
            Err(ImageBytecodeError::InvalidSourceRow {
                index: 1,
                pc: RAM_START_ADDRESS
            })
        ));
    }
}
