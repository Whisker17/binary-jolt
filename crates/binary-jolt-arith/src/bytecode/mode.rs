use binary_jolt_isa::BinaryMultiply;
use jolt_riscv::{SourceInstruction, SourceInstructionKind as Kind};
use thiserror::Error;

use super::MemoryFamily;
use crate::integer::MOpcode;
use crate::{Configuration, FamilyKind};

/// The instruction family and flavour of an `ADVICE` row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Mul(MOpcode),
    Gf(u8),
    Cl(u8),
}
impl Mode {
    /// The exact binary multiply keys share the source inline representation.
    pub fn for_instruction(instruction: &SourceInstruction) -> Option<Self> {
        let binary = (instruction.kind() == Kind::Inline)
            .then(|| instruction.row().inline.and_then(BinaryMultiply::from_key))
            .flatten();
        match binary {
            Some(binary) => Some(match binary {
                BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
                    Self::Cl(binary.flavour())
                }
                BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
                    Self::Gf(binary.flavour())
                }
            }),
            None => Self::for_source(instruction.kind()),
        }
    }

    /// The code an `ADVICE` row stores in its immediate. Codes come in blocks
    /// of 256: flavour `e` of block `k` has code `256·k + e`, and indices are
    /// append-only within a block, so a new flavour, operation or block never
    /// moves an assigned code.
    ///
    /// Block 0 holds RISC-V extensions: `Mul(o)` is `o`'s program-digest index
    /// (0 to 12) and `Cl(f)` is `13 + f`. Block 1 holds `F128` operations at
    /// index `8·op + s` for operation `op` and operand shape `s`, and the
    /// register pair is shape 7. `PortCall` assigns Keccak block 2 and Xbigint
    /// block 3 in the fixture. Each code fits in 31 bits, so the upper word
    /// is zero and the `Imm` column equals the code.
    pub const fn code(self) -> u32 {
        match self {
            Self::Mul(opcode) => opcode as u32,
            Self::Cl(flavour) => 13 + flavour as u32,
            Self::Gf(flavour) => 256 + 8 * flavour as u32 + 7,
        }
    }

    const fn family(self) -> FamilyKind {
        match self {
            Self::Gf(_) => FamilyKind::GfMultiply,
            Self::Cl(_) => FamilyKind::CarrylessMultiply,
            Self::Mul(_) => FamilyKind::IntegerM,
        }
    }

    /// Whether the flavour exists and the configuration admits its family.
    pub fn admitted(self, configuration: Configuration) -> bool {
        self.admit(configuration).is_ok()
    }

    pub(super) fn admit(self, configuration: Configuration) -> Result<(), LoweringError> {
        let family = self.family().spec();
        if !family
            .addon
            .is_some_and(|addon| configuration.contains(addon))
        {
            return Err(LoweringError::AbsentFamily {
                family: family.kind.code(),
            });
        }
        if !self.valid() {
            return Err(LoweringError::Mode { mode: self });
        }
        Ok(())
    }
}

/// An instruction family cannot be lowered in the selected configuration.
/// Family numbers are append-only precompile family identifiers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LoweringError {
    #[error("instruction family {family} is absent from the configuration")]
    AbsentFamily { family: u16 },
    #[error("instruction family {family} has no production lowering")]
    Unsupported { family: u16 },
    #[error("pair instruction at {pc} has invalid base register x{register}")]
    RegisterPair { pc: u64, register: u8 },
    #[error("invalid or repeated descriptor tag {tag}")]
    LaneTag { tag: u32 },
    #[error("invalid memory-family source encoding at {pc}")]
    Encoding { pc: u64 },
    #[error("invalid instruction family mode {mode:?}")]
    Mode { mode: Mode },
    #[error("unknown memory flavour {flavour}")]
    Flavour { flavour: u8 },
    #[error("layout configuration or RAM exponent does not match the port fixture")]
    PortFixtureLayout,
    #[error("compressed source instruction at {pc} is invalid for the port fixture")]
    CompressedSource { pc: u64 },
    #[error("inline key at {pc} is missing, stray or not a port-fixture family")]
    InlineKey { pc: u64 },
}

/// Source descriptions for instruction families and memory-family calls.
#[derive(Clone)]
pub enum LoweringInstruction {
    Source(SourceInstruction),
    Family {
        pc: u64,
        mode: Mode,
        rs1: u8,
        rs2: u8,
        rd: u8,
    },
    Call {
        pc: u64,
        family: MemoryFamily,
        flavour: u8,
    },
}

#[cfg(test)]
mod tests {
    use super::{MOpcode, Mode};
    use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
    use std::collections::HashSet;

    // keep: (c) one immediate distinguishes every contribution to the advice equation
    #[test]
    fn advice_codes_are_injective_across_families() {
        let mut codes = HashSet::new();
        let flags = (0..=u8::MAX).flat_map(|f| [Mode::Cl(f), Mode::Gf(f)]);
        for mode in MOpcode::ALL
            .into_iter()
            .map(Mode::Mul)
            .chain(flags.filter(|m| m.valid()))
        {
            assert!(codes.insert(mode.code()), "{mode:?}");
        }
        let ports = KeccakCall::ALL
            .into_iter()
            .map(PortCall::Keccak)
            .chain(BigintFlavour::all().map(PortCall::Bigint));
        for port in ports {
            if let PortCall::Bigint(flavour) = port {
                assert!(flavour.index() < 32);
                assert_eq!(port.advice_code(), 768 + u32::from(flavour.index()));
            }
            assert!(codes.insert(port.advice_code()), "{port:?}");
        }
    }
}
