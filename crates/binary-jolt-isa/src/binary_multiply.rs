//! Binary multiply encodings shared by decoding, bytecode lowering and execution.

use crate::{BinaryJoltExtension, SourceInlineKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryMultiply {
    Clmul,
    Clmulh,
    Clmulr,
    Fmul128,
    Fmacc128,
    Fhorner128,
}

impl BinaryMultiply {
    pub const fn is_pair(self) -> bool {
        matches!(self, Self::Fmul128 | Self::Fmacc128 | Self::Fhorner128)
    }

    pub const fn from_key(key: SourceInlineKey) -> Option<Self> {
        match (key.opcode, key.funct7, key.funct3) {
            (0x33, 5, 1) => Some(Self::Clmul),
            (0x33, 5, 3) => Some(Self::Clmulh),
            (0x33, 5, 2) => Some(Self::Clmulr),
            (0x0b, 0x60, 0) => Some(Self::Fmul128),
            (0x0b, 0x60, 1) => Some(Self::Fmacc128),
            (0x0b, 0x60, 2) => Some(Self::Fhorner128),
            _ => None,
        }
    }

    pub const fn extension(self) -> BinaryJoltExtension {
        match self {
            Self::Clmul | Self::Clmulh | Self::Clmulr => BinaryJoltExtension::Zbc,
            Self::Fmul128 | Self::Fmacc128 | Self::Fhorner128 => BinaryJoltExtension::Xgf128,
        }
    }

    pub const fn flavour(self) -> u8 {
        match self {
            Self::Clmul | Self::Fmul128 => 0,
            Self::Clmulh | Self::Fmacc128 => 1,
            Self::Clmulr | Self::Fhorner128 => 2,
        }
    }
}

/// Polynomial product over F2, retaining every coefficient through degree 126.
pub fn carryless_product(left: u64, right: u64) -> u128 {
    let mut product = 0;
    for bit in 0..64 {
        if (right >> bit) & 1 != 0 {
            product ^= u128::from(left) << bit;
        }
    }
    product
}

/// Product modulo x^128 + x^7 + x^2 + x + 1, in little-endian polynomial basis.
pub fn gf128_product(mut left: u128, mut right: u128) -> u128 {
    let mut product = 0;
    for _ in 0..128 {
        if right & 1 != 0 {
            product ^= left;
        }
        let carry = left >> 127;
        left <<= 1;
        if carry != 0 {
            left ^= 0x87;
        }
        right >>= 1;
    }
    product
}
