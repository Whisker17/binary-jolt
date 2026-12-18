use super::MemoryCall;
use jolt_riscv::{SourceInstruction, SourceInstructionKind as Kind};
use thiserror::Error;

use super::{Mode, INSTRUCTION_BYTES};
use crate::{variant::Shape, Codec, Configuration, Variant};

/// Sum of the nine bytecode column widths.
pub const BYTECODE_ROW_BITS: usize = 417;

/// A static bytecode row's variant byte: zero without a variant, its catalogue
/// index plus one otherwise. This differs from a configuration's dense selector.
pub const fn variant_code(variant: Option<Variant>) -> u8 {
    match variant {
        Some(variant) => variant.index() as u8 + 1,
        None => 0,
    }
}

/// The nine columns used by bytecode read checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BytecodeColumn {
    Valid,
    Variant,
    PC,
    Imm,
    FallThroughPC,
    PCPlusImm,
    Rs1Ra,
    Rs2Ra,
    RdWa,
}

impl BytecodeColumn {
    /// Columns in wire order.
    pub const ALL: [Self; 9] = [
        Self::Valid,
        Self::Variant,
        Self::PC,
        Self::Imm,
        Self::FallThroughPC,
        Self::PCPlusImm,
        Self::Rs1Ra,
        Self::Rs2Ra,
        Self::RdWa,
    ];
    /// Width: validity 1, variant and words 64, 32-bit register selectors for RV64I.
    pub const fn width(self) -> usize {
        match self {
            Self::Valid => 1,
            Self::Variant | Self::PC | Self::Imm | Self::FallThroughPC | Self::PCPlusImm => 64,
            Self::Rs1Ra | Self::Rs2Ra | Self::RdWa => Configuration::RV64I.register_count(),
        }
    }
}

// The Variant column is one word with one bit per variant.
const _: () = assert!(Variant::COUNT <= BytecodeColumn::Variant.width());

/// A malformed decoded RV64I source row.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BytecodeRowError {
    #[error("register {register} is outside x0..x31")]
    RegisterOutOfRange { register: u8 },
    #[error("{kind:?} is missing required operand {operand}")]
    MissingOperand { kind: Kind, operand: &'static str },
    #[error("{kind:?} immediate {immediate} is not representable in its instruction encoding")]
    ImmediateOutOfRange { kind: Kind, immediate: i128 },
}

/// A missing variant encodes a zero row. Fixture calls require a variant.
/// `Imm` is the decoded immediate, with `LowestAddress` subtracted for accesses;
/// `FallThroughPC = PC + 4` modulo `2^64`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct BytecodeRow {
    pub exit: bool,
    pub pair: bool,
    pub mode: Option<Mode>,
    pub tag: Option<LaneTag>,
    pub call: Option<MemoryCall>,
    pub variant: Option<Variant>,
    pub pc: u64,
    pub imm: u64,
    pub fall_through_pc: u64,
    /// Target read by the row's relations: normally `PC + Imm` modulo `2^64`;
    /// a port fixture may supply a slow-path entry.
    /// For read targets, the codec checks only the high-word window
    /// ([`Codec::pc_plus_imm_high_words`]). Unread targets must equal `PC`, as
    /// set by [`Self::canonicalize_pc_plus_imm`], including on advice rows.
    pub pc_plus_imm: u64,
    pub rs1: u8,
    pub rs2: u8,
    pub rd: u8,
}

/// One memory-family lane identifier; trusted lowering supplies both fields.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LaneTag {
    pub family: u8,
    pub tag: u16,
}

impl BytecodeRow {
    /// Reads normalized operands without decoding an instruction word. Required
    /// operands and immediate encoding ranges are checked. Unsupported kinds
    /// and compressed rows become invalid. The source is a decoded public program.
    pub fn from_source(
        instruction: &SourceInstruction,
        lowest_address: u64,
    ) -> Result<Self, BytecodeRowError> {
        let kind = instruction.kind();
        let source = instruction.row();
        if source.is_compressed {
            return Ok(Self::default());
        }
        let Some((variant, shape)) = Variant::source(kind) else {
            return Ok(Self::default());
        };
        let operands = source.operands;
        for register in [operands.rs1, operands.rs2, operands.rd]
            .into_iter()
            .flatten()
        {
            if usize::from(register) >= Configuration::RV64I.register_count() {
                return Err(BytecodeRowError::RegisterOutOfRange { register });
            }
        }
        let names = shape.operands();
        let required = |named: bool, value: Option<u8>, operand| {
            if named {
                value.ok_or(BytecodeRowError::MissingOperand { kind, operand })
            } else {
                Ok(0)
            }
        };
        let mut rs1 = required(names.rs1, operands.rs1, "rs1")?;
        let mut rs2 = required(names.rs2, operands.rs2, "rs2")?;
        let mut rd = required(names.rd, operands.rd, "rd")?;
        let immediate = operands.imm;
        let imm64 = immediate as u64;
        let signed = imm64 as i64;
        let pattern_representable =
            immediate >= i128::from(i64::MIN) && immediate <= i128::from(u64::MAX);
        let fits = pattern_representable
            && match shape {
                Shape::Register => immediate == 0,
                Shape::Immediate | Shape::MemoryLoad | Shape::MemoryStore => {
                    (-2048..=2047).contains(&signed)
                }
                Shape::Branch => (-4096..=4094).contains(&signed) && signed % 2 == 0,
                Shape::Jump => (-1_048_576..=1_048_574).contains(&signed) && signed % 2 == 0,
                Shape::Upper => i32::try_from(signed).is_ok() && imm64.trailing_zeros() >= 12,
                Shape::Shift => {
                    let mask = if matches!(kind, Kind::SLLIW | Kind::SRLIW | Kind::SRAIW) {
                        31
                    } else {
                        63
                    };
                    let tag = if matches!(kind, Kind::SRAI | Kind::SRAIW) {
                        0x400
                    } else {
                        0
                    };
                    imm64 & !mask == tag
                }
                Shape::System => immediate == i128::from(kind == Kind::EBREAK),
            };
        if !fits {
            return Err(BytecodeRowError::ImmediateOutOfRange { kind, immediate });
        }
        let imm = match shape {
            Shape::Register | Shape::System => 0,
            Shape::MemoryLoad | Shape::MemoryStore => imm64.wrapping_sub(lowest_address),
            Shape::Shift => {
                imm64
                    & if matches!(kind, Kind::SLLIW | Kind::SRLIW | Kind::SRAIW) {
                        31
                    } else {
                        63
                    }
            }
            Shape::Immediate | Shape::Branch | Shape::Jump | Shape::Upper => imm64,
        };
        if matches!(shape, Shape::MemoryLoad) {
            rs2 = rs1;
            rs1 = 0;
        } else if matches!(shape, Shape::MemoryStore) {
            rd = rs2;
            rs2 = rs1;
            rs1 = 0;
        } else if matches!(
            variant,
            Variant::SLL
                | Variant::SRL
                | Variant::SRA
                | Variant::SLLW
                | Variant::SRLW
                | Variant::SRAW
        ) {
            std::mem::swap(&mut rs1, &mut rs2);
        } else if variant == Variant::JALR {
            rs2 = rs1;
            rs1 = 0;
        }
        let pc = source.address as u64;
        Ok(Self {
            exit: false,
            pair: false,
            mode: None,
            tag: None,
            call: None,
            variant: Some(if rd == 0 {
                variant.with_rd_x0()
            } else {
                variant
            }),
            pc,
            imm,
            fall_through_pc: pc.wrapping_add(INSTRUCTION_BYTES),
            pc_plus_imm: pc.wrapping_add(imm),
            rs1,
            rs2,
            rd,
        })
    }

    /// Stores `PC` in `PCPlusImm` when no relation reads it
    /// ([`Codec::reads_pc_plus_imm`]), the canonical form the codec encodes.
    pub fn canonicalize_pc_plus_imm(&mut self, configuration: Configuration) {
        if self.variant.is_some() && !Codec::reads_pc_plus_imm(configuration, self) {
            self.pc_plus_imm = self.pc;
        }
    }

    /// `imm` with the RAM base added back only for access rows. Shift immediates
    /// retain only the semantic shift amount, without restoring instruction tags.
    pub fn source_imm(&self, lowest_address: u64) -> u64 {
        if self
            .variant
            .is_some_and(|variant| variant.access().is_some())
        {
            self.imm.wrapping_add(lowest_address)
        } else {
            self.imm
        }
    }

    /// Semantic columns with the configuration's dense variant and register names.
    pub fn column_for(&self, column: BytecodeColumn, configuration: Configuration) -> u64 {
        let Some(variant) = self.variant else {
            return 0;
        };
        match column {
            BytecodeColumn::Variant => configuration
                .selector(variant)
                .map_or(0, |index| 1_u64 << index),
            BytecodeColumn::Rs2Ra | BytecodeColumn::RdWa => {
                let register = if column == BytecodeColumn::Rs2Ra {
                    self.rs2
                } else {
                    self.rd
                };
                configuration
                    .register_names()
                    .position(|name| name == register)
                    .map_or(0, |index| 1_u64 << index)
            }
            BytecodeColumn::Valid
            | BytecodeColumn::PC
            | BytecodeColumn::Imm
            | BytecodeColumn::FallThroughPC
            | BytecodeColumn::PCPlusImm
            | BytecodeColumn::Rs1Ra => self.column(column),
        }
    }

    /// Column bit pattern, using one-hot variant and register selectors. Every
    /// column is zero for an invalid row. Malformed register fields give zero.
    #[inline]
    pub fn column(&self, column: BytecodeColumn) -> u64 {
        let Some(variant) = self.variant else {
            return 0;
        };
        let selector = |register: u8| {
            if usize::from(register) < Configuration::RV64I.register_count() {
                1_u64 << register
            } else {
                0
            }
        };
        match column {
            BytecodeColumn::Valid => 1,
            BytecodeColumn::Variant => 1_u64 << variant as u8,
            BytecodeColumn::PC => self.pc,
            BytecodeColumn::Imm => self.imm,
            BytecodeColumn::FallThroughPC => self.fall_through_pc,
            BytecodeColumn::PCPlusImm => self.pc_plus_imm,
            BytecodeColumn::Rs1Ra => selector(self.rs1),
            BytecodeColumn::Rs2Ra => selector(self.rs2),
            BytecodeColumn::RdWa => selector(self.rd),
        }
    }
}
