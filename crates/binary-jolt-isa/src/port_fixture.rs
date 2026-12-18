#[cfg(feature = "image")]
use crate::{decode_instruction, Stride};
use crate::{BinaryJoltExtension, Profile};
#[cfg(feature = "image")]
use jolt_program::ProgramError;
use jolt_riscv::SourceInlineKey;
#[cfg(feature = "image")]
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};

/// Decoder selection for profiles whose Keccak or Xbigint calls use ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortFixture {
    profile: Profile,
    scalar_fmul: bool,
}

impl PortFixture {
    pub const fn profile(self) -> Profile {
        self.profile
    }
}

impl PortFixture {
    /// Selects the port convention for profiles with a Keccak or Xbigint call.
    pub const fn new(profile: Profile) -> Option<Self> {
        if !profile.contains(BinaryJoltExtension::Xkeccak)
            && !profile.contains(BinaryJoltExtension::Xbigint)
        {
            return None;
        }
        Some(Self {
            profile,
            scalar_fmul: false,
        })
    }

    /// Enables scalar FMUL.M (advice 256) on a Keccak decoder fixture.
    pub const fn with_scalar_fmul(mut self) -> Option<Self> {
        if self.profile.contains(BinaryJoltExtension::Xkeccak) {
            self.scalar_fmul = true;
            Some(self)
        } else {
            None
        }
    }

    /// The only source-selected GF advice code assigned to this decoder fixture.
    pub fn gf_advice_code(self, key: SourceInlineKey) -> Option<u32> {
        (self.scalar_fmul && (key.opcode, key.funct7, key.funct3) == (0x0b, 0x70, 0)).then_some(256)
    }
}

#[cfg(feature = "image")]
impl PortFixture {
    /// Checks the fixture's four-byte text slots and its decoder-only scalar GF capability.
    pub fn decode_instruction(
        self,
        word: u32,
        address: u64,
        is_compressed: bool,
    ) -> Result<SourceInstruction, ProgramError> {
        if is_compressed {
            return Err(ProgramError::IllegalCompressedInstruction { address });
        }
        if !Stride::FULL.is_text_pc(address) {
            return Err(ProgramError::MalformedImage(
                "instruction address is not 4-byte aligned",
            ));
        }
        let key = SourceInlineKey {
            opcode: (word & 0x7f) as u8,
            funct3: ((word >> 12) & 7) as u8,
            funct7: (word >> 25) as u8,
        };
        if key.opcode != 0x0b || !(0x70..=0x7f).contains(&key.funct7) {
            return decode_instruction(word, address, false, &self.profile);
        }
        let _ = self
            .gf_advice_code(key)
            .ok_or(ProgramError::MalformedImage(
                "unsupported GF port operation or shape",
            ))?;
        let rd = ((word >> 7) & 31) as u8;
        if rd == 0 {
            return Err(ProgramError::MalformedImage(
                "invalid scalar GF port encoding",
            ));
        }
        Ok(SourceInstruction::new(
            Kind::Inline,
            SourceInstructionRow {
                address: address as usize,
                operands: NormalizedOperands {
                    rd: Some(rd),
                    rs1: Some(((word >> 15) & 31) as u8),
                    rs2: Some(((word >> 20) & 31) as u8),
                    imm: 0,
                },
                inline: Some(key),
                is_compressed: false,
            },
        ))
    }
}
