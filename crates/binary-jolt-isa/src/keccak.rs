//! Keccak source encodings shared by source decoding and execution.

use crate::SourceInlineKey;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serialization",
    derive(serde::Serialize, serde::Deserialize)
)]
#[repr(u8)]
pub enum KeccakCall {
    KeccakF = 0,
    KeccakFXor = 1,
    Sha3_256_64 = 2,
    Keccak256_64 = 3,
}

impl KeccakCall {
    pub const ALL: [Self; 4] = [
        Self::KeccakF,
        Self::KeccakFXor,
        Self::Sha3_256_64,
        Self::Keccak256_64,
    ];

    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::KeccakF),
            1 => Some(Self::KeccakFXor),
            2 => Some(Self::Sha3_256_64),
            3 => Some(Self::Keccak256_64),
            _ => None,
        }
    }

    pub const fn from_key(key: SourceInlineKey) -> Option<Self> {
        if key.opcode == 0x0b && key.funct7 == 0x61 {
            Self::from_index(key.funct3)
        } else {
            None
        }
    }

    /// Exact source encoding, including every reserved register field.
    pub const fn from_word(word: u32) -> Option<Self> {
        match word {
            0xc200_000b => Some(Self::KeccakF),
            0xc200_100b => Some(Self::KeccakFXor),
            0xc200_200b => Some(Self::Sha3_256_64),
            0xc200_300b => Some(Self::Keccak256_64),
            _ => None,
        }
    }

    pub const fn word(self) -> u32 {
        0xc200_000b | ((self as u32) << 12)
    }

    pub fn index(self) -> usize {
        self as usize
    }
}
