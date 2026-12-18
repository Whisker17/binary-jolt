//! Decode rows as XOR-linear maps on words. A term's wires define its bit map.

use crate::bytecode::BytecodeRow;
use crate::layout::{bit, BitsRow, Chunk, Layout, MultipleIndicators, SHEET_COLUMNS};
use crate::recipe::ram_address;
use crate::straddle::{crossing_digits, low_pos_mask, straddles};
use crate::variant::{Access, AccessKind, BranchCondition, KeyKind, Shift, ShiftKind, Variant};
use crate::words::BaseWords;
use crate::Configuration;
use thiserror::Error as ThisError;

/// Named input word; the final four sources hold a bit at position zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Source {
    Rs1Value,
    Rs2Value,
    RdWriteValue,
    Imm,
    FallThroughPC,
    PCPlusImm,
    PC,
    NextPC,
    Inc,
    RamReadValue,
    RamAddress,
    Pos,
    KeysDiffer,
    ShouldBranch,
    JalrLowBit,
    One,
    RdPreValue,
    PrevAddress,
    PrevFT2,
    LowestAddress,
}
impl Source {
    /// Source words in their declaration order.
    pub const ALL: [Self; 20] = [
        Self::Rs1Value,
        Self::Rs2Value,
        Self::RdWriteValue,
        Self::Imm,
        Self::FallThroughPC,
        Self::PCPlusImm,
        Self::PC,
        Self::NextPC,
        Self::Inc,
        Self::RamReadValue,
        Self::RamAddress,
        Self::Pos,
        Self::KeysDiffer,
        Self::ShouldBranch,
        Self::JalrLowBit,
        Self::One,
        Self::RdPreValue,
        Self::PrevAddress,
        Self::PrevFT2,
        Self::LowestAddress,
    ];
}
/// Linear sources of a destination post-value in the router bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RdWriteSource {
    RdPreValue,
    Inc,
}
impl Variant {
    /// Expands the destination post-value under this variant's XOR update.
    pub fn rd_write_sources(self) -> impl Iterator<Item = RdWriteSource> {
        std::iter::once(RdWriteSource::RdPreValue)
            .chain((!self.is_store()).then_some(RdWriteSource::Inc))
    }
}
/// Decoded inputs of the source bank; `pos` is interpreted as a word.
#[derive(Clone, Copy, Debug)]
pub struct SourceParts {
    pub inc: u64,
    pub ram_index: u64,
    pub pos: u8,
    pub keys_differ: bool,
    pub should_branch: bool,
    pub jalr_low_bit: bool,
}
impl SourceParts {
    /// Reads the source inputs with the layout's XOR-linear digit semantics.
    #[inline]
    pub fn from_bits(layout: &Layout, bits: &BitsRow) -> Self {
        Self::with_digits(layout, bits, layout.ram_index(bits), layout.pos(bits))
    }

    /// Checks each chunk once, selecting its sheet by its absolute column.
    /// Position and address digits reuse the checked indicator reads.
    #[inline]
    pub fn from_checked_bits<'a>(
        layout: &Layout,
        sheet: impl Fn(usize) -> &'a BitsRow,
    ) -> Result<(u64, Self), MultipleIndicators> {
        let index = |chunks: &[Chunk]| -> Result<u64, MultipleIndicators> {
            let mut value = 0;
            let mut shift = 0;
            for chunk in chunks {
                value |= u64::from(
                    chunk.checked_digit(sheet(usize::from(chunk.start()) / SHEET_COLUMNS))?,
                ) << shift;
                shift += chunk.bits();
            }
            Ok(value)
        };
        let bytecode_index = index(layout.bytecode_ra())?;
        let ram_index = index(layout.ram_ra())?;
        let pos = index(&layout.pos_ra())? as u8;
        Ok((
            bytecode_index,
            Self::with_digits(layout, sheet(0), ram_index, pos),
        ))
    }

    #[inline]
    fn with_digits(layout: &Layout, bits: &BitsRow, ram_index: u64, pos: u8) -> Self {
        Self {
            inc: layout.inc(bits),
            ram_index,
            pos,
            keys_differ: bit(bits, layout.keys_differ()),
            should_branch: bit(bits, layout.should_branch()),
            jalr_low_bit: bit(bits, layout.jalr_low_bit()),
        }
    }
}

/// Stack values of the named source words.
#[derive(Clone, Copy, Debug)]
pub struct Sources([u64; 20]);
impl Sources {
    /// RamAddress follows [`crate::recipe::RAM_ADDRESS`]; flag sources
    /// are the committed bits.
    #[inline]
    pub fn new(layout: &Layout, row: &BytecodeRow, base: &BaseWords, bits: &BitsRow) -> Self {
        Self::from_parts(
            row,
            base,
            SourceParts::from_bits(layout, bits),
            layout.lowest_address(),
        )
    }
    /// Builds the source words from decoded parts; address arithmetic
    /// wraps just as the committed-row constructor does.
    #[inline]
    pub fn from_parts(
        row: &BytecodeRow,
        base: &BaseWords,
        parts: SourceParts,
        lowest_address: u64,
    ) -> Self {
        let pos = u64::from(parts.pos);
        Self([
            base.rs1_value,
            base.rs2_value,
            base.rd_write_value,
            row.imm,
            row.fall_through_pc,
            row.pc_plus_imm,
            row.pc,
            base.next_pc,
            parts.inc,
            base.ram_read_value,
            ram_address(parts.ram_index, pos),
            pos,
            u64::from(parts.keys_differ),
            u64::from(parts.should_branch),
            u64::from(parts.jalr_low_bit),
            1,
            base.rd_pre_value,
            base.prev_address,
            base.prev_ft2,
            lowest_address,
        ])
    }
    /// The named source's integer bit pattern.
    #[inline]
    pub fn get(&self, source: Source) -> u64 {
        self.0.get(source as usize).copied().unwrap_or(0)
    }
}
/// Invalid copy/fill descriptor; both input and output positions must fit a word.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum TermError {
    #[error("term length {len} is outside 1..=64")]
    LengthOutOfRange { len: u8 },
    #[error("term source range from {from} with length {len} and fill {fill} leaves the word")]
    SourceRangeOutOfRange { from: u8, len: u8, fill: bool },
    #[error("term output range to {to} with length {len} leaves the word")]
    OutputRangeOutOfRange { to: u8, len: u8 },
}
/// XOR source[from+i] into output[to+i], or source[from] into each output bit for fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term {
    source: Source,
    from: u8,
    to: u8,
    len: u8,
    fill: bool,
}
impl Term {
    /// Checks 1 <= len <= 64, to+len <= 64, and from+len <= 64 for copies.
    /// A fill reads only from, which must be below 64.
    pub const fn new(
        source: Source,
        from: u8,
        to: u8,
        len: u8,
        fill: bool,
    ) -> Result<Self, TermError> {
        if len == 0 || len > 64 {
            return Err(TermError::LengthOutOfRange { len });
        }
        if from >= 64 || (!fill && from as u16 + len as u16 > 64) {
            return Err(TermError::SourceRangeOutOfRange { from, len, fill });
        }
        if to as u16 + len as u16 > 64 {
            return Err(TermError::OutputRangeOutOfRange { to, len });
        }
        Ok(Self::constant(source, from, to, len, fill))
    }
    const fn constant(source: Source, from: u8, to: u8, len: u8, fill: bool) -> Self {
        Self {
            source,
            from,
            to,
            len,
            fill,
        }
    }
    /// Named source word.
    #[inline]
    pub const fn source(self) -> Source {
        self.source
    }
    /// First source bit, or the repeated bit for a fill.
    #[inline]
    pub const fn from(self) -> u8 {
        self.from
    }
    /// First output bit.
    #[inline]
    pub const fn to(self) -> u8 {
        self.to
    }
    /// Number of output bits.
    #[inline]
    pub const fn length(self) -> u8 {
        self.len
    }
    /// Whether one source bit is repeated.
    #[inline]
    pub const fn fill(self) -> bool {
        self.fill
    }
    /// The word map ((source >> from) & mask(len)) << to; fills repeat source[from].
    #[inline]
    pub fn eval(self, sources: &Sources) -> u64 {
        let value = sources.get(self.source) >> self.from;
        let mask = u64::MAX >> (64 - self.len);
        if self.fill {
            if value & 1 == 0 {
                0
            } else {
                mask << self.to
            }
        } else {
            (value & mask) << self.to
        }
    }
    /// Lists (output bit, source bit) pairs defining this term.
    pub fn wires(self) -> impl Iterator<Item = Wire> {
        (0..self.len).map(move |i| Wire {
            out: self.to + i,
            source: self.source,
            bit: self.from + if self.fill { 0 } else { i },
        })
    }
}
/// One contribution output[out] += source[bit].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wire {
    pub out: u8,
    pub source: Source,
    pub bit: u8,
}
/// Static XOR sum of copy/fill terms.
pub type Form = &'static [Term];
/// Adder (`left ⊞ right = sum` modulo 2^64), AND (`left & right = out`),
/// or comparison rails whose ordered keys select `less_than`.
#[derive(Clone, Copy, Debug)]
pub enum Rails {
    None,
    Adder { left: Form, right: Form, sum: Form },
    And { left: Form, right: Form, out: Form },
    Compare { keys: KeyKind, less_than: Form },
}
/// Decode-table row. The three expected/control forms are XOR sums;
/// control places equality-branch, alignment, and shift residuals in bits 1..=10.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub rails: Rails,
    pub rd_expected: Form,
    pub next_pc_expected: Form,
    pub control: Form,
    pub crossing_control: Option<CrossingControl>,
    pub shift: Option<Shift>,
    pub access: Option<Access>,
    pub branch: Option<BranchCondition>,
}
/// The low Pos indicators summed into control bit 3 on a Zicclsm access line.
#[derive(Clone, Copy, Debug)]
pub struct CrossingControl {
    width: u8,
}

impl CrossingControl {
    pub const BIT: usize = 3;

    pub fn digits(self) -> impl Iterator<Item = u8> {
        crossing_digits(self.width)
    }

    pub fn evaluate(self, pos_indicators: u64) -> u64 {
        u64::from((pos_indicators & u64::from(low_pos_mask(self.width))).count_ones() & 1)
            << Self::BIT
    }
}

/// At most two terms, stored inline, for a positional shift or memory output.
#[derive(Clone, Copy, Debug)]
pub struct ShortForm {
    terms: [Term; 2],
    len: u8,
}
impl ShortForm {
    const EMPTY: Self = Self {
        terms: [Term::constant(Source::One, 0, 0, 1, false); 2],
        len: 0,
    };
    fn one(term: Term) -> Self {
        Self {
            terms: [term, term],
            len: 1,
        }
    }
    fn two(a: Term, b: Term) -> Self {
        Self {
            terms: [a, b],
            len: 2,
        }
    }
    /// The active XOR terms; padding is never exposed.
    #[inline]
    pub fn terms(&self) -> &[Term] {
        self.terms.get(..usize::from(self.len)).unwrap_or(&[])
    }
}
/// Invalid positional selector for a short form.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum FormError {
    #[error("shift position {pos} is outside 0..64")]
    ShiftPositionOutOfRange { pos: u8 },
    #[error("access byte offset {offset} is outside 0..8")]
    AccessOffsetOutOfRange { offset: u8 },
}
/// ShiftOutput over Rs1Value at Pos=p. W outputs sign-extend bit 31;
/// at p>=32 SLLW/SRLW are zero and SRAW repeats bit 31.
#[inline]
pub fn shift_form(kind: ShiftKind, pos: u8) -> Result<ShortForm, FormError> {
    if pos >= 64 {
        return Err(FormError::ShiftPositionOutOfRange { pos });
    }
    let copy = |from, to, len| Term::constant(Source::Rs2Value, from, to, len, false);
    let fill = |from, to, len| Term::constant(Source::Rs2Value, from, to, len, true);
    Ok(match kind {
        ShiftKind::SLL => ShortForm::one(copy(0, pos, 64 - pos)),
        ShiftKind::SRL => ShortForm::one(copy(pos, 0, 64 - pos)),
        ShiftKind::SRA => {
            let first = copy(pos, 0, 64 - pos);
            if pos == 0 {
                ShortForm::one(first)
            } else {
                ShortForm::two(first, fill(63, 64 - pos, pos))
            }
        }
        ShiftKind::SLLW => {
            if pos >= 32 {
                ShortForm::EMPTY
            } else {
                ShortForm::two(copy(0, pos, 32 - pos), fill(31 - pos, 32, 32))
            }
        }
        ShiftKind::SRLW => {
            if pos >= 32 {
                ShortForm::EMPTY
            } else if pos == 0 {
                ShortForm::two(copy(0, 0, 32), fill(31, 32, 32))
            } else {
                ShortForm::one(copy(pos, 0, 32 - pos))
            }
        }
        ShiftKind::SRAW => {
            if pos >= 32 {
                ShortForm::one(fill(31, 0, 64))
            } else {
                ShortForm::two(copy(pos, 0, 32 - pos), fill(31, 32 - pos, 32 + pos))
            }
        }
    })
}
/// LoadOutput copies min(8w,64-8a) bits from byte offset a. Signed subword
/// loads repeat their sign bit when the full subword lies inside the word; stores give zero.
#[inline]
pub fn load_form(kind: AccessKind, offset: u8) -> Result<ShortForm, FormError> {
    if offset >= 8 {
        return Err(FormError::AccessOffsetOutOfRange { offset });
    }
    if kind.is_store()
        || matches!(
            kind,
            AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0
        )
    {
        return Ok(ShortForm::EMPTY);
    }
    let from = offset * 8;
    let width = kind.width() * 8;
    let len = width.min(64 - from);
    let copy = Term::constant(Source::RamReadValue, from, 0, len, false);
    Ok(
        if matches!(kind, AccessKind::LB | AccessKind::LH | AccessKind::LW) && from + width <= 64 {
            ShortForm::two(
                copy,
                Term::constant(
                    Source::RamReadValue,
                    from + width - 1,
                    width,
                    64 - width,
                    true,
                ),
            )
        } else {
            ShortForm::one(copy)
        },
    )
}
/// Under Zicclsm a straddling load with a nonzero destination expects
/// `RdPreValue XOR Inc`. The value check binds the result to both RAM reads.
pub fn load_form_for(
    kind: AccessKind,
    offset: u8,
    configuration: Configuration,
) -> Result<ShortForm, FormError> {
    if offset >= 8 {
        return Err(FormError::AccessOffsetOutOfRange { offset });
    }
    if configuration.zicclsm()
        && !kind.is_store()
        && !matches!(
            kind,
            AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0
        )
        && straddles(kind, offset)
    {
        let held = Term::constant(Source::RdPreValue, 0, 0, 64, false);
        return Ok(ShortForm::two(
            held,
            Term::constant(Source::Inc, 0, 0, 64, false),
        ));
    }
    load_form(kind, offset)
}
/// The catalogue next-PC correction for an access that crosses a word.
pub fn straddle_form(kind: AccessKind, offset: u8) -> Result<ShortForm, FormError> {
    if offset >= 8 {
        return Err(FormError::AccessOffsetOutOfRange { offset });
    }
    Ok(if straddles(kind, offset) {
        ShortForm::two(
            Term::constant(Source::FallThroughPC, 0, 0, 64, false),
            Term::constant(Source::PCPlusImm, 0, 0, 64, false),
        )
    } else {
        ShortForm::EMPTY
    })
}
/// StoreInc = the old RAM subword XOR RdPreValue's low subword at byte offset a;
/// bytes beyond bit 63 are absent. Loads give zero.
#[inline]
pub fn store_form(kind: AccessKind, offset: u8) -> Result<ShortForm, FormError> {
    if offset >= 8 {
        return Err(FormError::AccessOffsetOutOfRange { offset });
    }
    if !kind.is_store() {
        return Ok(ShortForm::EMPTY);
    }
    let to = offset * 8;
    let len = (kind.width() * 8).min(64 - to);
    Ok(ShortForm::two(
        Term::constant(Source::RamReadValue, to, to, len, false),
        Term::constant(Source::RdPreValue, 0, to, len, false),
    ))
}
/// Under the fused lowering a straddling store has the empty form, so its
/// native residual forces `Inc = 0`; the StraddleStore record writes both words.
#[inline]
pub fn store_form_for(
    kind: AccessKind,
    offset: u8,
    configuration: Configuration,
) -> Result<ShortForm, FormError> {
    if configuration.zicclsm() && straddles(kind, offset) {
        return Ok(ShortForm::EMPTY);
    }
    store_form(kind, offset)
}
/// XOR sum of term maps, computed without allocation.
#[inline]
pub fn eval(form: &[Term], sources: &Sources) -> u64 {
    form.iter()
        .fold(0, |value, term| value ^ term.eval(sources))
}

const RS1: Form = &[Term::constant(Source::Rs1Value, 0, 0, 64, false)];
const RS2: Form = &[Term::constant(Source::Rs2Value, 0, 0, 64, false)];
const COMBINED: Form = &[
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
    Term::constant(Source::Imm, 0, 0, 64, false),
];
const COMBINED_W: Form = &[
    Term::constant(Source::Rs2Value, 0, 32, 32, false),
    Term::constant(Source::Imm, 0, 32, 32, false),
];
const AMOUNT: Form = &[
    Term::constant(Source::Rs1Value, 0, 0, 64, false),
    Term::constant(Source::Imm, 0, 0, 64, false),
];
const RD_PRE: Form = &[Term::constant(Source::RdPreValue, 0, 0, 64, false)];
const PREV_ADDRESS: Form = &[Term::constant(Source::PrevAddress, 0, 0, 64, false)];
const LOWEST_ADDRESS: Form = &[Term::constant(Source::LowestAddress, 0, 0, 64, false)];
const PREV_FT2: Form = &[Term::constant(Source::PrevFT2, 0, 0, 64, false)];
const IMM: Form = &[Term::constant(Source::Imm, 0, 0, 64, false)];
const RD: Form = &[Term::constant(Source::RdWriteValue, 0, 0, 64, false)];
const FT: Form = &[Term::constant(Source::FallThroughPC, 0, 0, 64, false)];
const PC_IMM: Form = &[Term::constant(Source::PCPlusImm, 0, 0, 64, false)];
const PC: Form = &[Term::constant(Source::PC, 0, 0, 64, false)];
const NEXT_PC: Form = &[Term::constant(Source::NextPC, 0, 0, 64, false)];
const RAM_ADDRESS: Form = &[Term::constant(Source::RamAddress, 0, 0, 64, false)];
const RS1_W: Form = &[Term::constant(Source::Rs1Value, 0, 32, 32, false)];
const RS2_W: Form = &[Term::constant(Source::Rs2Value, 0, 32, 32, false)];
const RD_W: Form = &[Term::constant(Source::RdWriteValue, 0, 32, 32, false)];
const RD_SEXT: Form = &[
    Term::constant(Source::RdWriteValue, 0, 0, 32, false),
    Term::constant(Source::RdWriteValue, 31, 32, 32, true),
];
const RD_BIT: Form = &[Term::constant(Source::RdWriteValue, 0, 0, 1, false)];
const SIGNED_RS1: Form = &[
    Term::constant(Source::Rs1Value, 0, 0, 64, false),
    Term::constant(Source::One, 0, 63, 1, false),
];
const SIGNED_RS2: Form = &[
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
    Term::constant(Source::One, 0, 63, 1, false),
];
const SIGNED_COMBINED: Form = &[
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
    Term::constant(Source::Imm, 0, 0, 64, false),
    Term::constant(Source::One, 0, 63, 1, false),
];
const JALR_SUM: Form = &[
    Term::constant(Source::NextPC, 0, 0, 64, false),
    Term::constant(Source::JalrLowBit, 0, 0, 1, false),
];
/// Taken-branch correction = FallThroughPC XOR PCPlusImm.
pub const BRANCH_FORM: Form = &[
    Term::constant(Source::FallThroughPC, 0, 0, 64, false),
    Term::constant(Source::PCPlusImm, 0, 0, 64, false),
];
impl KeyKind {
    /// Signed keys flip bit 63; unsigned keys copy operands; Equality uses
    /// (Rs1Value XOR Rs2Value, 0).
    #[inline]
    pub const fn keys(self) -> (Form, Form) {
        match self {
            Self::SignedRs2 => (SIGNED_RS1, SIGNED_RS2),
            Self::SignedCombined => (SIGNED_RS1, SIGNED_COMBINED),
            Self::UnsignedRs2 => (RS1, RS2),
            Self::UnsignedCombined => (RS1, COMBINED),
            Self::Equality => (RS1_XOR_RS2, &[]),
        }
    }
}

const RS1_XOR_RS2: Form = &[
    Term::constant(Source::Rs1Value, 0, 0, 64, false),
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
];
const XOR_COMBINED: Form = &[
    Term::constant(Source::Rs1Value, 0, 0, 64, false),
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
    Term::constant(Source::Imm, 0, 0, 64, false),
];
/// `x | y = x ^ y ^ (x & y)`: the AND output of OR rows.
const OR_AND: Form = &[
    Term::constant(Source::Imm, 0, 0, 64, false),
    Term::constant(Source::RdWriteValue, 0, 0, 64, false),
    Term::constant(Source::Rs1Value, 0, 0, 64, false),
    Term::constant(Source::Rs2Value, 0, 0, 64, false),
];
/// Shift controls: Pos equals the low six amount bits, or five for word shifts.
const SHIFT_RS2: Form = &[
    Term::constant(Source::Pos, 0, 5, 6, false),
    Term::constant(Source::Rs1Value, 0, 5, 6, false),
    Term::constant(Source::Imm, 0, 5, 6, false),
];
const SHIFT_RS2_W: Form = &[
    Term::constant(Source::Pos, 0, 5, 6, false),
    Term::constant(Source::Rs1Value, 0, 5, 5, false),
    Term::constant(Source::Imm, 0, 5, 5, false),
];
/// Alignment controls: the low `log2(width)` bits of Pos are zero.
const JALR_CONTROL: Form = &[Term::constant(Source::NextPC, 0, 2, 1, false)];
const ALIGN_2: Form = &[Term::constant(Source::Pos, 0, 2, 1, false)];
const ALIGN_4: Form = &[Term::constant(Source::Pos, 0, 2, 2, false)];
const ALIGN_8: Form = &[Term::constant(Source::Pos, 0, 2, 3, false)];
/// Equality-branch controls: ShouldBranch equals KeysDiffer, negated for BEQ.
const EQUAL_CONTROL: Form = &[
    Term::constant(Source::ShouldBranch, 0, 1, 1, false),
    Term::constant(Source::One, 0, 1, 1, false),
    Term::constant(Source::KeysDiffer, 0, 1, 1, false),
];
const NOT_EQUAL_CONTROL: Form = &[
    Term::constant(Source::ShouldBranch, 0, 1, 1, false),
    Term::constant(Source::KeysDiffer, 0, 1, 1, false),
];
const SHOULD_BRANCH: Form = &[Term::constant(Source::ShouldBranch, 0, 0, 1, false)];
const SHOULD_NOT_BRANCH: Form = &[
    Term::constant(Source::ShouldBranch, 0, 0, 1, false),
    Term::constant(Source::One, 0, 0, 1, false),
];

/// The `NOOP` row, and the base of every row: no rails, empty forms, fall-through.
const NOOP: Line = Line {
    rails: Rails::None,
    rd_expected: &[],
    next_pc_expected: FT,
    control: &[],
    crossing_control: None,
    shift: None,
    access: None,
    branch: None,
};

const fn adder(left: Form, right: Form, sum: Form, rd_expected: Form) -> Line {
    Line {
        rails: Rails::Adder { left, right, sum },
        rd_expected,
        ..NOOP
    }
}

const fn and(left: Form, right: Form, out: Form) -> Line {
    Line {
        rails: Rails::And { left, right, out },
        rd_expected: RD,
        ..NOOP
    }
}

/// Set-less-than: the key comparison is the destination bit.
const fn set_less_than(keys: KeyKind) -> Line {
    Line {
        rails: Rails::Compare {
            keys,
            less_than: RD_BIT,
        },
        rd_expected: RD_BIT,
        ..NOOP
    }
}

/// Pos is the shift amount, at which `shift_form` gives the destination.
const fn shift(kind: ShiftKind) -> Line {
    Line {
        control: if kind.is_word() {
            SHIFT_RS2_W
        } else {
            SHIFT_RS2
        },
        shift: Some(Shift {
            kind,
            amount: AMOUNT,
        }),
        ..NOOP
    }
}

/// `Rs1Value + Imm = RamAddress`, aligned to the access width.
const fn access(kind: AccessKind) -> Line {
    let control: Form = match kind {
        AccessKind::LB | AccessKind::LBU | AccessKind::SB => &[],
        AccessKind::LH | AccessKind::LHU | AccessKind::SH | AccessKind::LOAD2_X0 => ALIGN_2,
        AccessKind::LW | AccessKind::LWU | AccessKind::SW | AccessKind::LOAD4_X0 => ALIGN_4,
        AccessKind::LD | AccessKind::SD | AccessKind::LOAD8_X0 => ALIGN_8,
    };
    Line {
        control,
        access: Some(Access {
            width: kind.width(),
            kind: Some(kind),
        }),
        ..adder(
            RS2,
            IMM,
            RAM_ADDRESS,
            if kind.is_store() { RD_PRE } else { &[] },
        )
    }
}

/// A load to x0 has the row of a load of its width, without an output kind.
const fn load_x0(width_of: AccessKind) -> Line {
    Line {
        access: Some(Access {
            width: width_of.width(),
            kind: None,
        }),
        ..access(width_of)
    }
}

/// Equality branches check ShouldBranch against KeysDiffer in the control; ordered
/// branches take ShouldBranch from the key comparison.
const fn branch(condition: BranchCondition, keys: KeyKind) -> Line {
    let (less_than, control): (Form, Form) = match condition {
        BranchCondition::Equal => (&[], EQUAL_CONTROL),
        BranchCondition::NotEqual => (&[], NOT_EQUAL_CONTROL),
        BranchCondition::Less => (SHOULD_BRANCH, &[]),
        BranchCondition::NotLess => (SHOULD_NOT_BRANCH, &[]),
    };
    Line {
        rails: Rails::Compare { keys, less_than },
        control,
        branch: Some(condition),
        ..NOOP
    }
}

/// The decode row of each variant.
const fn decode(variant: Variant) -> Line {
    match variant {
        Variant::ADD => adder(RS1, COMBINED, RD, RD),
        Variant::SUB => adder(RS2, RD, RS1, RD),
        Variant::ADDW => adder(RS1_W, COMBINED_W, RD_W, RD_SEXT),
        Variant::SUBW => adder(RS2_W, RD_W, RS1_W, RD_SEXT),
        Variant::AND => and(RS1, COMBINED, RD),
        Variant::OR => and(RS1, COMBINED, OR_AND),
        Variant::XOR => Line {
            rd_expected: XOR_COMBINED,
            ..NOOP
        },
        Variant::SLT => set_less_than(KeyKind::SignedCombined),
        Variant::SLTU => set_less_than(KeyKind::UnsignedCombined),
        Variant::SLL => shift(ShiftKind::SLL),
        Variant::SRL => shift(ShiftKind::SRL),
        Variant::SRA => shift(ShiftKind::SRA),
        Variant::SLLW => shift(ShiftKind::SLLW),
        Variant::SRLW => shift(ShiftKind::SRLW),
        Variant::SRAW => shift(ShiftKind::SRAW),
        Variant::LB => access(AccessKind::LB),
        Variant::LH => access(AccessKind::LH),
        Variant::LW => access(AccessKind::LW),
        Variant::LD => access(AccessKind::LD),
        Variant::LBU => access(AccessKind::LBU),
        Variant::LHU => access(AccessKind::LHU),
        Variant::LWU => access(AccessKind::LWU),
        Variant::SB => access(AccessKind::SB),
        Variant::SH => access(AccessKind::SH),
        Variant::SW => access(AccessKind::SW),
        Variant::SD => access(AccessKind::SD),
        Variant::BEQ => branch(BranchCondition::Equal, KeyKind::Equality),
        Variant::BNE => branch(BranchCondition::NotEqual, KeyKind::Equality),
        Variant::BLT => branch(BranchCondition::Less, KeyKind::SignedRs2),
        Variant::BGE => branch(BranchCondition::NotLess, KeyKind::SignedRs2),
        Variant::BLTU => branch(BranchCondition::Less, KeyKind::UnsignedRs2),
        Variant::BGEU => branch(BranchCondition::NotLess, KeyKind::UnsignedRs2),
        Variant::JAL => Line {
            rd_expected: FT,
            next_pc_expected: PC_IMM,
            ..NOOP
        },
        Variant::JALR => Line {
            next_pc_expected: NEXT_PC,
            ..adder(RS2, IMM, JALR_SUM, FT)
        },
        Variant::AUIPC => Line {
            rd_expected: PC_IMM,
            ..NOOP
        },
        Variant::NOOP => NOOP,
        Variant::ECALL | Variant::EBREAK | Variant::SUCCESS => Line {
            next_pc_expected: PC,
            ..NOOP
        },
        Variant::JAL_X0 => Line {
            next_pc_expected: PC_IMM,
            ..NOOP
        },
        Variant::JALR_X0 => Line {
            next_pc_expected: NEXT_PC,
            ..adder(RS2, IMM, JALR_SUM, &[])
        },
        Variant::LOAD1_X0 => load_x0(AccessKind::LB),
        Variant::LOAD2_X0 => load_x0(AccessKind::LH),
        Variant::LOAD4_X0 => load_x0(AccessKind::LW),
        Variant::LOAD8_X0 => load_x0(AccessKind::LD),
        Variant::CAPADDR => adder(PREV_ADDRESS, LOWEST_ADDRESS, RD, RD),
        Variant::CAPRET => Line {
            rd_expected: PREV_FT2,
            ..NOOP
        },
        Variant::ADVICE => Line {
            rd_expected: RD,
            ..NOOP
        },
    }
}

/// Applies only rules that change arithmetic lines; static placement is later lowering.
pub fn line(variant: Variant, configuration: Configuration) -> Line {
    let mut line = decode(variant);
    if configuration.zicclsm() {
        if let Some(access) = line.access {
            line.control = &[];
            line.crossing_control = (access.width >= 2).then_some(CrossingControl {
                width: access.width,
            });
        }
        if variant == Variant::LOAD2_X0 {
            line.access = Some(Access {
                width: 2,
                kind: Some(AccessKind::LOAD2_X0),
            });
        }
        if variant == Variant::LOAD4_X0 {
            line.access = Some(Access {
                width: 4,
                kind: Some(AccessKind::LOAD4_X0),
            });
        }
        if variant == Variant::LOAD8_X0 {
            line.access = Some(Access {
                width: 8,
                kind: Some(AccessKind::LOAD8_X0),
            });
        }
    }
    if configuration.ap() && matches!(variant, Variant::JALR | Variant::JALR_X0) {
        line.control = JALR_CONTROL;
    }
    line
}

/// `decode` of every variant at its index.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an out-of-bounds index fails the build"
)]
pub(crate) static DECODE_TABLE: [Line; Variant::COUNT] = {
    let mut table = [NOOP; Variant::COUNT];
    let mut rest: &[Variant] = &Variant::ALL;
    while let [variant, tail @ ..] = rest {
        table[variant.index()] = decode(*variant);
        rest = tail;
    }
    table
};

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert checked descriptor and selector contracts"
)]
mod tests;
