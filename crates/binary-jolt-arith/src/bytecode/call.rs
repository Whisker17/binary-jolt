use crate::{Configuration, FamilyKind, KeccakCall, KeccakCallExt};
use binary_jolt_isa::{bigint_from_key, BigintFlavour};
use jolt_riscv::SourceInlineKey;
/// Memory-family kinds in the program key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MemoryFamily {
    Keccak = FamilyKind::Keccak.code() as u8,
    Bigint = FamilyKind::Bigint.code() as u8,
}

impl MemoryFamily {
    pub const fn kind(self) -> u8 {
        self as u8
    }

    pub const fn from_kind(kind: u8) -> Option<Self> {
        if kind == Self::Keccak.kind() {
            Some(Self::Keccak)
        } else if kind == Self::Bigint.kind() {
            Some(Self::Bigint)
        } else {
            None
        }
    }

    pub const fn enabled(self, configuration: Configuration) -> bool {
        let kind = match self {
            Self::Keccak => FamilyKind::Keccak,
            Self::Bigint => FamilyKind::Bigint,
        };
        match kind.spec().addon {
            Some(addon) => configuration.contains(addon),
            None => false,
        }
    }
}

/// A checked call lowered to an advice row with the ISA port catalogue's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryCall {
    Keccak(KeccakCall),
    Bigint(BigintFlavour),
}

impl MemoryCall {
    pub fn from_key(key: SourceInlineKey) -> Option<Self> {
        KeccakCall::from_key(key)
            .map(Self::Keccak)
            .or_else(|| bigint_from_key(key).map(Self::Bigint))
    }

    pub(super) fn from_index(family: MemoryFamily, flavour: u8) -> Option<Self> {
        match family {
            MemoryFamily::Keccak => KeccakCall::from_index(flavour).map(Self::Keccak),
            MemoryFamily::Bigint => BigintFlavour::from_index(flavour).map(Self::Bigint),
        }
    }

    pub const fn family(self) -> u8 {
        self.kind().kind()
    }

    pub const fn kind(self) -> MemoryFamily {
        match self {
            Self::Keccak(_) => MemoryFamily::Keccak,
            Self::Bigint(_) => MemoryFamily::Bigint,
        }
    }

    pub(super) fn opcode(self) -> u8 {
        match self {
            Self::Keccak(flavour) => flavour.call_opcode(),
            Self::Bigint(flavour) => 112 + flavour.index(),
        }
    }
}

/// Tags for an assigned bigint flavour in lane order.
pub fn bigint_lane_tags(index: u8) -> Option<impl Iterator<Item = u16>> {
    BigintFlavour::from_index(index).map(tags_for_bigint)
}

fn tags_for_bigint(flavour: BigintFlavour) -> impl Iterator<Item = u16> {
    (0..flavour.ports().len()).flat_map(move |port| {
        (0..BigintFlavour::WORDS)
            .map(move |word| 1025 + 32 * u16::from(flavour.index()) + 8 * port as u16 + word as u16)
    })
}
