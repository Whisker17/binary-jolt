//! The Xbigint flavour catalogue: prime slots, operations, memory ports and
//! source words. It is `no_std` and has no dependencies, so guest code takes
//! its instruction words from the same `const` source as the decoder.

#![no_std]
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

use core::ops::RangeInclusive;

// Prime slots follow the fixed table in the bigint design.
const MODULI: &[[u64; BigintFlavour::WORDS]] = &[
    [0xffff_fffe_ffff_fc2f, u64::MAX, u64::MAX, u64::MAX],
    [
        0xbfd2_5e8c_d036_4141,
        0xbaae_dce6_af48_a03b,
        u64::MAX - 1,
        u64::MAX,
    ],
    [u64::MAX, 0x0000_0000_ffff_ffff, 0, 0xffff_ffff_0000_0001],
    [
        0xf3b9_cac2_fc63_2551,
        0xbce6_faad_a717_9e84,
        u64::MAX,
        0xffff_ffff_0000_0000,
    ],
    [
        0x3c20_8c16_d87c_fd47,
        0x9781_6a91_6871_ca8d,
        0xb850_45b6_8181_585d,
        0x3064_4e72_e131_a029,
    ],
];

/// The discriminant is the low bit of the flavour index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BigintOperation {
    MulMod = 0,
    InvMod = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BigintFlavour {
    slot: u8,
    operation: BigintOperation,
}

#[derive(Clone, Copy, Debug)]
pub struct BigintPort {
    pub base_register: u8,
    pub output: bool,
}

impl BigintFlavour {
    pub const WORDS: usize = 4;
    /// The custom-0 `funct7` values that the encoding assigns to `SLOT_CAP` slots.
    pub const FUNCT7: RangeInclusive<u32> = Self::FIRST_FUNCT7..=Self::LAST_FUNCT7;
    const OPCODE: u32 = 0x0b;
    const FIRST_FUNCT7: u32 = 0x62;
    const LAST_FUNCT7: u32 = Self::FIRST_FUNCT7 + (2 * Self::SLOT_CAP as u32 - 1) / 8;
    const SLOT_CAP: usize = 16;
    /// The number of assigned flavours: `MULMOD` and `INVMOD` for each assigned slot.
    pub const COUNT: usize = 2 * if MODULI.len() < Self::SLOT_CAP {
        MODULI.len()
    } else {
        Self::SLOT_CAP
    };

    /// All assigned operations in flavour index order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..Self::COUNT as u8).filter_map(Self::from_index)
    }

    pub const fn from_slot(slot: usize, inverse: bool) -> Option<Self> {
        if slot >= Self::SLOT_CAP || slot >= MODULI.len() {
            return None;
        }
        Some(Self {
            slot: slot as u8,
            operation: if inverse {
                BigintOperation::InvMod
            } else {
                BigintOperation::MulMod
            },
        })
    }

    pub const fn from_index(index: u8) -> Option<Self> {
        Self::from_slot((index / 2) as usize, index & 1 != 0)
    }

    /// Decodes an exact source word: `rd`, `rs1` and `rs2` must be zero.
    pub const fn from_word(word: u32) -> Option<Self> {
        let funct7 = word >> 25;
        if word & 0x01ff_8f80 != 0
            || word & 0x7f != Self::OPCODE
            || funct7 < Self::FIRST_FUNCT7
            || funct7 > Self::LAST_FUNCT7
        {
            return None;
        }
        Self::from_index((8 * (funct7 - Self::FIRST_FUNCT7) + ((word >> 12) & 7)) as u8)
    }

    pub const fn word(self) -> u32 {
        let index = self.index() as u32;
        ((Self::FIRST_FUNCT7 + index / 8) << 25) | ((index % 8) << 12) | Self::OPCODE
    }

    pub const fn index(self) -> u8 {
        2 * self.slot + self.operation as u8
    }

    pub const fn prime_slot(self) -> usize {
        self.slot as usize
    }

    pub const fn operation(self) -> BigintOperation {
        self.operation
    }

    pub const fn is_inverse(self) -> bool {
        matches!(self.operation, BigintOperation::InvMod)
    }

    /// The fixed modulus in little-endian 64-bit limbs.
    #[expect(clippy::indexing_slicing, reason = "from_slot checks the private slot")]
    pub const fn modulus(self) -> [u64; Self::WORDS] {
        MODULI[self.prime_slot()]
    }

    pub const fn ports(self) -> &'static [BigintPort] {
        const A0: BigintPort = BigintPort {
            base_register: 10,
            output: false,
        };
        if self.is_inverse() {
            &[
                A0,
                BigintPort {
                    base_register: 11,
                    output: true,
                },
            ]
        } else {
            &[
                A0,
                BigintPort {
                    base_register: 11,
                    output: false,
                },
                BigintPort {
                    base_register: 12,
                    output: true,
                },
            ]
        }
    }
}
