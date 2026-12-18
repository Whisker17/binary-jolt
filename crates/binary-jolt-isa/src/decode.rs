use jolt_program::{image::decode::decode_instruction as decode_upstream, ProgramError};
use jolt_riscv::{
    NormalizedOperands, SourceInlineKey, SourceInstruction, SourceInstructionKind,
    SourceInstructionRow, JOLT_SUCCESS_WORD,
};

use crate::{BigintFlavour, BinaryJoltExtension, BinaryMultiply, KeccakCall, Profile, Stride};

/// Decodes a normalized RV64 word and checks admission under the Binary Jolt profile.
pub fn decode_instruction(
    word: u32,
    address: u64,
    is_compressed: bool,
    profile: &Profile,
) -> Result<SourceInstruction, ProgramError> {
    if !profile.supports_compressed() && (is_compressed || !Stride::FULL.is_text_pc(address)) {
        return decode_upstream(word, address, is_compressed, profile.base_isa());
    }
    if word == JOLT_SUCCESS_WORD {
        return decode_upstream(word, address, is_compressed, profile.upstream_for_success());
    }

    let key = SourceInlineKey {
        opcode: (word & 0x7f) as u8,
        funct3: ((word >> 12) & 0x7) as u8,
        funct7: (word >> 25) as u8,
    };
    let extension = match (key.opcode, key.funct7) {
        (0x0b, 0x61) => {
            if KeccakCall::from_word(word).is_none() {
                return Err(ProgramError::MalformedImage("invalid Keccak encoding"));
            }
            BinaryJoltExtension::Xkeccak
        }
        (0x0b, funct7) if BigintFlavour::FUNCT7.contains(&u32::from(funct7)) => {
            if is_compressed || BigintFlavour::from_word(word).is_none() {
                return Err(ProgramError::MalformedImage(
                    "invalid or unassigned Xbigint encoding",
                ));
            }
            BinaryJoltExtension::Xbigint
        }
        (0x0b, 0x62..=0x6f) => {
            return Err(ProgramError::MalformedImage(
                "unassigned memory-family encoding",
            ));
        }
        _ => match BinaryMultiply::from_key(key) {
            Some(binary) => binary.extension(),
            None if key.opcode == 0x0b && profile.contains(BinaryJoltExtension::Xkeccak) => {
                return Err(ProgramError::MalformedImage("unknown custom-0 encoding"));
            }
            None => return decode_upstream(word, address, is_compressed, profile.base_isa()),
        },
    };
    if !profile.contains(extension) {
        return Err(ProgramError::IllegalSourceInstruction(
            SourceInstructionKind::Inline,
        ));
    }

    Ok(SourceInstruction::new(
        SourceInstructionKind::Inline,
        SourceInstructionRow {
            address: address as usize,
            operands: NormalizedOperands {
                rd: Some(((word >> 7) & 0x1f) as u8),
                rs1: Some(((word >> 15) & 0x1f) as u8),
                rs2: Some(((word >> 20) & 0x1f) as u8),
                imm: 0,
            },
            inline: Some(key),
            is_compressed,
        },
    ))
}

#[cfg(test)]
mod tests;
