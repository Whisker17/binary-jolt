//! Fixed bytecode selector indices and kinds read from the decode table.

use crate::decode::{Form, Line, Rails, DECODE_TABLE};
use crate::Configuration;
use jolt_riscv::SourceInstructionKind as Kind;

macro_rules! variants {
    ($($variant:ident = $index:literal,)+) => {
        /// Catalogue discriminant of a bytecode selector.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        #[expect(
            non_camel_case_types,
            reason = "selector names follow instruction mnemonics"
        )]
        pub enum Variant {
            $($variant = $index,)+
        }

        impl Variant {
            /// Number of catalogue slots, including the retired discriminants.
            pub const COUNT: usize = Self::SUCCESS.index() + 1;
            /// Variants in wire order, skipping reserved discriminants.
            pub const ALL: [Self; [$($index,)+].len()] = [$(Self::$variant,)+];
            /// Resolves an occupied wire discriminant.
            pub const fn from_index(index: usize) -> Option<Self> {
                match index {
                    $($index => Some(Self::$variant),)+
                    _ => None,
                }
            }
            /// Width of a variant index, `ceil(log2(COUNT))`: the selector digit and its
            /// short-space slots.
            pub const SELECTOR_BITS: usize = Self::COUNT.next_power_of_two().ilog2() as usize;
            /// Indices a selector digit addresses; reserved indices select no variant.
            pub const SELECTOR_ROWS: usize = 1 << Self::SELECTOR_BITS;
        }
    };
}

variants! {
    ADD = 0,
    SUB = 1,
    ADDW = 2,
    SUBW = 3,
    AND = 4,
    OR = 5,
    XOR = 6,
    SLT = 7,
    SLTU = 8,
    SLL = 9,
    SRL = 10,
    SRA = 11,
    SLLW = 12,
    SRLW = 13,
    SRAW = 14,
    LB = 15,
    LH = 16,
    LW = 17,
    LD = 18,
    LBU = 19,
    LHU = 20,
    LWU = 21,
    SB = 22,
    SH = 23,
    SW = 24,
    SD = 25,
    BEQ = 26,
    BNE = 27,
    BLT = 28,
    BGE = 29,
    BLTU = 30,
    BGEU = 31,
    JAL = 32,
    JALR = 33,
    AUIPC = 34,
    NOOP = 35,
    ECALL = 36,
    EBREAK = 37,
    JAL_X0 = 38,
    JALR_X0 = 39,
    LOAD1_X0 = 40,
    LOAD2_X0 = 41,
    LOAD4_X0 = 42,
    LOAD8_X0 = 43,
    CAPADDR = 44,
    CAPRET = 45,
    ADVICE = 46,
    // Discriminants 47–49 are reserved for retired lane rows.
    SUCCESS = 50,
}

impl Variant {
    /// Position of this variant in the one-hot bytecode column.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Identity of an RV64I source kind or of `jolt.success` written to a nonzero destination,
    /// and its operand shape. Unsupported source kinds return None.
    pub(crate) fn source(kind: Kind) -> Option<(Self, Shape)> {
        SOURCE_VARIANTS
            .iter()
            .find_map(|&(source, variant, shape)| (source == kind).then_some((variant, shape)))
    }
    /// The variant of this variant's rows with destination x0: register writes become `NOOP`,
    /// jumps and loads their no-write variants, and variants without a register write stay.
    pub(crate) const fn with_rd_x0(self) -> Self {
        match self {
            Self::JAL => Self::JAL_X0,
            Self::JALR => Self::JALR_X0,
            Self::LB | Self::LBU => Self::LOAD1_X0,
            Self::LH | Self::LHU => Self::LOAD2_X0,
            Self::LW | Self::LWU => Self::LOAD4_X0,
            Self::LD => Self::LOAD8_X0,
            Self::ADD
            | Self::SUB
            | Self::ADDW
            | Self::SUBW
            | Self::AND
            | Self::OR
            | Self::XOR
            | Self::SLT
            | Self::SLTU
            | Self::SLL
            | Self::SRL
            | Self::SRA
            | Self::SLLW
            | Self::SRLW
            | Self::SRAW
            | Self::AUIPC
            | Self::NOOP
            | Self::ADVICE => Self::NOOP,
            Self::SB
            | Self::SH
            | Self::SW
            | Self::SD
            | Self::BEQ
            | Self::BNE
            | Self::BLT
            | Self::BGE
            | Self::BLTU
            | Self::BGEU
            | Self::ECALL
            | Self::EBREAK
            | Self::JAL_X0
            | Self::JALR_X0
            | Self::LOAD1_X0
            | Self::LOAD2_X0
            | Self::LOAD4_X0
            | Self::LOAD8_X0
            | Self::CAPADDR
            | Self::CAPRET
            | Self::SUCCESS => self,
        }
    }

    /// The static decode-table row at this variant's index.
    #[inline]
    pub fn line(self) -> &'static Line {
        self.entry(&DECODE_TABLE)
    }
    /// Decode line under the configuration's alignment and expansion-row rules.
    pub fn line_for(self, configuration: Configuration) -> Line {
        crate::decode::line(self, configuration)
    }
    /// Register operands named by this variant's rows.
    #[inline]
    pub fn operands(self) -> Operands {
        *self.entry(&OPERANDS)
    }
    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "COUNT covers the catalogue through its largest discriminant, SUCCESS"
    )]
    fn entry<T>(self, table: &'static [T; Self::COUNT]) -> &'static T {
        &table[self.index()]
    }
    /// Shift selector and its register or immediate amount source.
    #[inline]
    pub fn shift(self) -> Option<Shift> {
        self.line().shift
    }
    /// Access width and kind; loads to x0 carry width with no output kind.
    #[inline]
    pub fn access(self) -> Option<Access> {
        self.line().access
    }
    /// Comparison-key selector, present exactly on compare rails.
    #[inline]
    pub fn key_kind(self) -> Option<KeyKind> {
        match self.line().rails {
            Rails::Compare { keys, .. } => Some(keys),
            Rails::None | Rails::Adder { .. } | Rails::And { .. } => None,
        }
    }
    /// Branch predicate selector.
    #[inline]
    pub fn branch(self) -> Option<BranchCondition> {
        self.line().branch
    }
    /// Store = the decode row names a store AccessKind.
    #[inline]
    pub fn is_store(self) -> bool {
        self.access()
            .and_then(|access| access.kind)
            .is_some_and(AccessKind::is_store)
    }
    /// Whether the RAM increment is fixed by the ordinary store data.
    pub fn binds_store_value(self) -> bool {
        self.is_store()
    }
    /// Digit of this variant in a kind selector column: the selector index, or 0 for the
    /// one-entry branch and store selectors. None when the variant selects nothing there.
    #[inline]
    pub fn kind_digit(self, selector: KindSelector) -> Option<usize> {
        match selector {
            KindSelector::Shift => self.shift().map(|shift| shift.kind.index()),
            KindSelector::Access => self
                .access()
                .and_then(|access| access.kind)
                .map(AccessKind::index),
            KindSelector::Key => self.key_kind().map(KeyKind::index),
            KindSelector::Branch => self.branch().map(|_| 0),
            KindSelector::Store => self.is_store().then_some(0),
        }
    }
}

/// Kind selector columns read from the decode table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KindSelector {
    Shift,
    Access,
    Key,
    Branch,
    Store,
}
impl KindSelector {
    /// All selectors in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Shift,
        Self::Access,
        Self::Key,
        Self::Branch,
        Self::Store,
    ];
    /// Position in `ALL`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
    /// Bits of the selector's digit: the least `b` with `2^b` at least its kind count.
    /// The one-entry `Branch` and `Store` selectors have none.
    pub const fn bits(self) -> usize {
        let kinds = match self {
            Self::Shift => ShiftKind::ALL.len(),
            Self::Access => AccessKind::ALL.len(),
            Self::Key => KeyKind::ALL.len(),
            Self::Branch | Self::Store => 1,
        };
        kinds.next_power_of_two().ilog2() as usize
    }
}

const SOURCE_VARIANTS: [(Kind, Variant, Shape); 53] = [
    (Kind::ADD, Variant::ADD, Shape::Register),
    (Kind::ADDI, Variant::ADD, Shape::Immediate),
    (Kind::SUB, Variant::SUB, Shape::Register),
    (Kind::ADDW, Variant::ADDW, Shape::Register),
    (Kind::ADDIW, Variant::ADDW, Shape::Immediate),
    (Kind::SUBW, Variant::SUBW, Shape::Register),
    (Kind::AND, Variant::AND, Shape::Register),
    (Kind::ANDI, Variant::AND, Shape::Immediate),
    (Kind::OR, Variant::OR, Shape::Register),
    (Kind::ORI, Variant::OR, Shape::Immediate),
    (Kind::XOR, Variant::XOR, Shape::Register),
    (Kind::XORI, Variant::XOR, Shape::Immediate),
    (Kind::SLT, Variant::SLT, Shape::Register),
    (Kind::SLTI, Variant::SLT, Shape::Immediate),
    (Kind::SLTU, Variant::SLTU, Shape::Register),
    (Kind::SLTIU, Variant::SLTU, Shape::Immediate),
    (Kind::SLL, Variant::SLL, Shape::Register),
    (Kind::SRL, Variant::SRL, Shape::Register),
    (Kind::SRA, Variant::SRA, Shape::Register),
    (Kind::SLLI, Variant::SLL, Shape::Shift),
    (Kind::SRLI, Variant::SRL, Shape::Shift),
    (Kind::SRAI, Variant::SRA, Shape::Shift),
    (Kind::SLLW, Variant::SLLW, Shape::Register),
    (Kind::SRLW, Variant::SRLW, Shape::Register),
    (Kind::SRAW, Variant::SRAW, Shape::Register),
    (Kind::SLLIW, Variant::SLLW, Shape::Shift),
    (Kind::SRLIW, Variant::SRLW, Shape::Shift),
    (Kind::SRAIW, Variant::SRAW, Shape::Shift),
    (Kind::LB, Variant::LB, Shape::MemoryLoad),
    (Kind::LH, Variant::LH, Shape::MemoryLoad),
    (Kind::LW, Variant::LW, Shape::MemoryLoad),
    (Kind::LD, Variant::LD, Shape::MemoryLoad),
    (Kind::LBU, Variant::LBU, Shape::MemoryLoad),
    (Kind::LHU, Variant::LHU, Shape::MemoryLoad),
    (Kind::LWU, Variant::LWU, Shape::MemoryLoad),
    (Kind::SB, Variant::SB, Shape::MemoryStore),
    (Kind::SH, Variant::SH, Shape::MemoryStore),
    (Kind::SW, Variant::SW, Shape::MemoryStore),
    (Kind::SD, Variant::SD, Shape::MemoryStore),
    (Kind::BEQ, Variant::BEQ, Shape::Branch),
    (Kind::BNE, Variant::BNE, Shape::Branch),
    (Kind::BLT, Variant::BLT, Shape::Branch),
    (Kind::BGE, Variant::BGE, Shape::Branch),
    (Kind::BLTU, Variant::BLTU, Shape::Branch),
    (Kind::BGEU, Variant::BGEU, Shape::Branch),
    (Kind::JAL, Variant::JAL, Shape::Jump),
    (Kind::JALR, Variant::JALR, Shape::Immediate),
    (Kind::LUI, Variant::ADD, Shape::Upper),
    (Kind::AUIPC, Variant::AUIPC, Shape::Upper),
    (Kind::FENCE, Variant::NOOP, Shape::System),
    (Kind::ECALL, Variant::ECALL, Shape::System),
    (Kind::EBREAK, Variant::EBREAK, Shape::System),
    (Kind::JoltSuccess, Variant::SUCCESS, Shape::System),
];

pub(crate) fn source_kinds() -> impl Iterator<Item = Kind> {
    SOURCE_VARIANTS.iter().map(|&(kind, _, _)| kind)
}

/// RV64I operand shape of a source instruction kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Register,
    Immediate,
    Shift,
    MemoryLoad,
    MemoryStore,
    Branch,
    Jump,
    Upper,
    System,
}
impl Shape {
    /// The register operands the shape names. `BytecodeRow::from_source` requires each of
    /// them and writes register 0 for the others, ignoring an unnamed operand once its range
    /// check passes.
    pub(crate) const fn operands(self) -> Operands {
        let (rs1, rs2, rd) = match self {
            Self::Register => (true, true, true),
            Self::Immediate | Self::Shift | Self::MemoryLoad => (true, false, true),
            Self::MemoryStore | Self::Branch => (true, true, false),
            Self::Jump | Self::Upper => (false, false, true),
            Self::System => (false, false, false),
        };
        Operands { rs1, rs2, rd }
    }
}

/// Register operands a row names; a row selects register 0 for an operand it does not name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operands {
    pub rs1: bool,
    pub rs2: bool,
    pub rd: bool,
}
impl Operands {
    const NONE: Self = Self {
        rs1: false,
        rs2: false,
        rd: false,
    };
    const fn union(self, other: Self) -> Self {
        Self {
            rs1: self.rs1 || other.rs1,
            rs2: self.rs2 || other.rs2,
            rd: self.rd || other.rd,
        }
    }
}

/// A variant names the union of the operands of the source shapes whose rows decode to it,
/// with a nonzero destination or with x0. `NOOP` merges register, immediate, shift, upper and
/// system rows, which erases their operand presence, so it names all three: an operand its
/// source row does not name selects x0, which reads the replayed register state like any other.
/// The build fails if a variant is reached by no source row, which would leave it naming none.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an out-of-bounds index fails the build"
)]
static OPERANDS: [Operands; Variant::COUNT] = {
    let mut table = [Operands::NONE; Variant::COUNT];
    let mut rest: &[(Kind, Variant, Shape)] = &SOURCE_VARIANTS;
    while let [(_, variant, shape), tail @ ..] = rest {
        let mut operands = shape.operands();
        if matches!(shape, Shape::MemoryLoad) {
            operands = Operands {
                rs1: false,
                rs2: true,
                rd: true,
            };
        }
        if matches!(shape, Shape::MemoryStore) {
            operands = Operands {
                rs1: false,
                rs2: true,
                rd: true,
            };
        }
        if matches!(
            *variant,
            Variant::SLL
                | Variant::SRL
                | Variant::SRA
                | Variant::SLLW
                | Variant::SRLW
                | Variant::SRAW
                | Variant::JALR
        ) {
            operands = Operands {
                rs1: matches!(shape, Shape::Register),
                rs2: true,
                rd: true,
            };
        }
        let own = variant.index();
        table[own] = table[own].union(operands);
        let x0 = variant.with_rd_x0().index();
        table[x0] = table[x0].union(operands);
        rest = tail;
    }
    table[Variant::CAPADDR.index()] = Operands {
        rs1: false,
        rs2: false,
        rd: true,
    };
    table[Variant::CAPRET.index()] = Operands {
        rs1: false,
        rs2: false,
        rd: true,
    };
    table[Variant::ADVICE.index()] = Operands {
        rs1: true,
        rs2: true,
        rd: true,
    };
    table
};

/// Shift selector index, independent of register/immediate encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShiftKind {
    SLL,
    SRL,
    SRA,
    SLLW,
    SRLW,
    SRAW,
}
impl ShiftKind {
    /// All selectors in wire order.
    pub const ALL: [Self; 6] = [
        Self::SLL,
        Self::SRL,
        Self::SRA,
        Self::SLLW,
        Self::SRLW,
        Self::SRAW,
    ];
    /// Position in its selector column.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Load/store selector index; widths are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[expect(
    non_camel_case_types,
    reason = "access kinds follow instruction mnemonics"
)]
pub enum AccessKind {
    LB,
    LH,
    LW,
    LD,
    LBU,
    LHU,
    LWU,
    SB,
    SH,
    SW,
    SD,
    LOAD2_X0,
    LOAD4_X0,
    LOAD8_X0,
    // Discriminant 14 is reserved.
}
impl AccessKind {
    /// All selectors in wire order.
    pub const ALL: [Self; 14] = [
        Self::LB,
        Self::LH,
        Self::LW,
        Self::LD,
        Self::LBU,
        Self::LHU,
        Self::LWU,
        Self::SB,
        Self::SH,
        Self::SW,
        Self::SD,
        Self::LOAD2_X0,
        Self::LOAD4_X0,
        Self::LOAD8_X0,
    ];
    /// Position in its selector column.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Comparison-key selector index, in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KeyKind {
    SignedRs2,
    SignedCombined,
    UnsignedRs2,
    UnsignedCombined,
    Equality,
}
impl KeyKind {
    /// All selectors in wire order.
    pub const ALL: [Self; 5] = [
        Self::SignedRs2,
        Self::SignedCombined,
        Self::UnsignedRs2,
        Self::UnsignedCombined,
        Self::Equality,
    ];
    /// Position in its selector column.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

impl ShiftKind {
    /// Whether the control rail restricts the shift amount to five bits.
    #[inline]
    pub const fn is_word(self) -> bool {
        matches!(self, Self::SLLW | Self::SRLW | Self::SRAW)
    }
}
impl AccessKind {
    /// The natural access width w in bytes.
    #[inline]
    pub const fn width(self) -> u8 {
        match self {
            Self::LB | Self::LBU | Self::SB => 1,
            Self::LH | Self::LHU | Self::SH | Self::LOAD2_X0 => 2,
            Self::LW | Self::LWU | Self::SW | Self::LOAD4_X0 => 4,
            Self::LD | Self::SD | Self::LOAD8_X0 => 8,
        }
    }
    /// Store selector, used to split Inc between registers and RAM.
    #[inline]
    pub const fn is_store(self) -> bool {
        matches!(self, Self::SB | Self::SH | Self::SW | Self::SD)
    }
}
/// Branch predicate: Equal/NotEqual use KeysDiffer, Less/NotLess use the key ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchCondition {
    Equal,
    NotEqual,
    Less,
    NotLess,
}
impl BranchCondition {
    /// All predicates in declaration order.
    pub const ALL: [Self; 4] = [Self::Equal, Self::NotEqual, Self::Less, Self::NotLess];
}
/// Shift selector and amount source (Rs2Value or Imm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shift {
    pub kind: ShiftKind,
    pub amount: Form,
}
/// Access width w; kind is absent for LOADw_X0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub width: u8,
    pub kind: Option<AccessKind>,
}

#[cfg(test)]
mod tests {
    use jolt_riscv::SourceExtension;

    use super::*;

    // keep: (d) source decoder's admitted instruction set
    #[test]
    fn source_variants_are_exactly_the_rv64i_kinds_and_jolt_success() {
        for &kind in Kind::ALL {
            assert_eq!(
                Variant::source(kind).is_some(),
                kind.source_extension() == Some(SourceExtension::Rv64I)
                    || kind == Kind::JoltSuccess,
                "{kind:?}"
            );
        }
    }
}
