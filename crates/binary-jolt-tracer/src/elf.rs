use binary_jolt_isa::{
    decode_elf_instructions_with_mode, decode_elf_with_mode, DecodeMode, Profile,
};
use jolt_program::ProgramError;
use jolt_riscv::SourceInstruction;
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use tracer::instruction::Instruction;

/// Decodes ELF source instructions without expanding them into Jolt bytecode.
///
/// The selected profile determines instruction legality. Returns instructions,
/// initial memory bytes, the program end and the entry address. A source row
/// with no tracer counterpart is malformed.
#[expect(
    clippy::type_complexity,
    reason = "the four-value tuple returned by tracer::decode"
)]
pub fn decode_with_profile(
    elf: &[u8],
    profile: &Profile,
) -> Result<(Vec<Instruction>, Vec<(u64, u8)>, u64, u64), ProgramError> {
    decode_with_mode(elf, profile, DecodeMode::Strict)
}

/// Decodes executable sections in source mode, ignoring mapping symbols.
///
/// In `DataHoles`, words that the profile rejects are omitted from the instruction
/// list while their bytes remain in initial memory. Compressed profiles do not
/// support this mode. Instruction indices in source rows refer to this list when
/// the backend uses the same mode.
#[expect(
    clippy::type_complexity,
    reason = "the four-value tuple returned by tracer::decode"
)]
pub fn decode_with_mode(
    elf: &[u8],
    profile: &Profile,
    mode: DecodeMode,
) -> Result<(Vec<Instruction>, Vec<(u64, u8)>, u64, u64), ProgramError> {
    let image = decode_elf_with_mode(elf, profile, mode)?;
    let instructions = convert_source_instructions(image.instructions)?;
    Ok((
        instructions,
        image.memory_init,
        image.program_end,
        image.entry_address,
    ))
}

/// Decodes executable instructions, program end, and entry address in source mode
/// without materialising the byte-level `memory_init` vector.
pub fn decode_instructions_with_mode(
    elf: &[u8],
    profile: &Profile,
    mode: DecodeMode,
) -> Result<(Vec<Instruction>, u64, u64), ProgramError> {
    let (source_instructions, program_end, entry_address) =
        decode_elf_instructions_with_mode(elf, profile, mode)?;
    let instructions = convert_source_instructions(source_instructions)?;
    Ok((instructions, program_end, entry_address))
}

pub(crate) fn convert_source_instructions_slice(
    source_instructions: &[SourceInstruction],
) -> Result<Vec<Instruction>, ProgramError> {
    if source_instructions.len() >= 16_384 && rayon::current_num_threads() > 1 {
        return source_instructions
            .par_iter()
            .map(|&instruction| {
                Instruction::try_from_source_instruction(instruction)
                    .map_err(ProgramError::MalformedImage)
            })
            .collect();
    }
    let mut instructions = Vec::with_capacity(source_instructions.len());
    for &instruction in source_instructions {
        instructions.push(
            Instruction::try_from_source_instruction(instruction)
                .map_err(ProgramError::MalformedImage)?,
        );
    }
    Ok(instructions)
}

fn convert_source_instructions(
    source_instructions: Vec<SourceInstruction>,
) -> Result<Vec<Instruction>, ProgramError> {
    convert_source_instructions_slice(&source_instructions)
}

#[cfg(test)]
mod tests {
    use super::{decode_with_mode, decode_with_profile};
    use binary_jolt_isa::{DecodeMode, Profile};
    use jolt_program::ProgramError;
    use jolt_riscv::{SourceInstructionKind as Kind, JOLT_SUCCESS_WORD};
    use tracer::decode;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
    use tracer::instruction::{
        addi::ADDI, format::format_i::FormatI, format::format_j::FormatJ, jal::JAL, Instruction,
    };

    fn tiny_guest_elf() -> Vec<u8> {
        build_elf64(
            &[0x0010_0093, 0x0020_8113, JOLT_SUCCESS_WORD],
            &[],
            StrtabOrder::GnuLd,
        )
    }

    // keep: (c) the Instruction view matches independently specified source rows and memory
    #[test]
    fn decode_with_rv64i_returns_unexpanded_source_image() {
        let elf = build_elf64(
            &[
                0x0010_0093, // addi x1, x0, 1
                0x0020_8113, // addi x2, x1, 2
                0x0000_006f, // jal x0, 0
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        let expected = (
            vec![
                Instruction::ADDI(ADDI {
                    address: 0x8000_0000,
                    operands: FormatI {
                        rd: 1,
                        rs1: 0,
                        imm: 1,
                    },
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                }),
                Instruction::ADDI(ADDI {
                    address: 0x8000_0004,
                    operands: FormatI {
                        rd: 2,
                        rs1: 1,
                        imm: 2,
                    },
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                }),
                Instruction::JAL(JAL {
                    address: 0x8000_0008,
                    operands: FormatJ { rd: 0, imm: 0 },
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                }),
            ],
            [
                0x93, 0x00, 0x10, 0x00, 0x13, 0x81, 0x20, 0x00, 0x6f, 0x00, 0x00, 0x00,
            ]
            .into_iter()
            .enumerate()
            .map(|(offset, byte)| (0x8000_0000 + offset as u64, byte))
            .collect::<Vec<_>>(),
            0x8000_000c,
            0x8000_0000,
        );
        assert_eq!(
            decode_with_profile(&elf, &Profile::RV64I).unwrap(),
            expected
        );
        assert_eq!(decode(&elf), expected);
    }

    // keep: (a) RV64I source decoding rejects MUL
    #[test]
    fn decode_with_rv64i_rejects_appended_mul() {
        let elf = build_elf64(
            &[
                0x0010_0093, // addi x1, x0, 1
                0x0020_8113, // addi x2, x1, 2
                0x0000_006f, // jal x0, 0
                0x0220_81b3, // mul x3, x1, x2
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        assert!(matches!(
            decode_with_profile(&elf, &Profile::RV64I),
            Err(ProgramError::IllegalSourceInstruction(Kind::MUL))
        ));
    }

    // keep: (a) DataHoles preserves bytes while omitting rejected instruction slots
    #[test]
    fn decode_with_mode_keeps_data_bytes_and_dense_instruction_indices() {
        let elf = build_elf64(
            &[0x0010_0093, 0x8000_0010, 0, 0x0000_006f],
            &[],
            StrtabOrder::GnuLd,
        );
        let expected = (
            vec![
                Instruction::ADDI(ADDI {
                    address: 0x8000_0000,
                    operands: FormatI {
                        rd: 1,
                        rs1: 0,
                        imm: 1,
                    },
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                }),
                Instruction::JAL(JAL {
                    address: 0x8000_000c,
                    operands: FormatJ { rd: 0, imm: 0 },
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                }),
            ],
            [
                0x93, 0x00, 0x10, 0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x6f, 0x00,
                0x00, 0x00,
            ]
            .into_iter()
            .enumerate()
            .map(|(offset, byte)| (0x8000_0000 + offset as u64, byte))
            .collect::<Vec<_>>(),
            0x8000_0010,
            0x8000_0000,
        );
        assert_eq!(
            decode_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles).unwrap(),
            expected
        );
        for result in [
            decode_with_profile(&elf, &Profile::RV64I),
            decode_with_mode(&elf, &Profile::RV64I, DecodeMode::Strict),
        ] {
            assert!(matches!(
                result,
                Err(ProgramError::IllegalCompressedInstruction {
                    address: 0x8000_0004
                })
            ));
        }
    }

    // keep: (a) DataHoles rejects compressed profiles before ELF parsing
    #[test]
    fn decode_with_mode_rejects_compressed_profiles_before_parsing() {
        let elf = tiny_guest_elf();
        for bytes in [elf.as_slice(), b"not an ELF".as_slice()] {
            assert!(matches!(
                decode_with_mode(bytes, &Profile::RV64IMC, DecodeMode::DataHoles),
                Err(ProgramError::MalformedImage(
                    "decode mode unsupported by profile"
                ))
            ));
        }
    }
}
