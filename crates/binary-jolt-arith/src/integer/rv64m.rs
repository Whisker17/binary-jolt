//! The thirteen RV64M instructions as eight shapes of one product core, and
//! their honest record encoder.

use std::sync::OnceLock;

use jolt_riscv::SourceInstructionKind as Kind;

use super::class::{ClassError, Comparison, IntegerClass, Key, LessThan, SignExtension};
use super::form::{Equation, LinearForm};
use super::view::{RecordFlag, RecordWord, ViewKind};
use super::Width;
use crate::decode::SourceParts;
use crate::Mode;

/// One M record on a Boolean assignment: the three virtual source words, the
/// committed advice word, and the trace fields the sparse checks read on the
/// record's `ADVICE` cycle. A malformed assignment is any value of these
/// fields; the relation, not this type, decides acceptance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Record {
    pub rs1: u64,
    pub rs2: u64,
    /// The full 64-bit destination word after the write.
    pub rd: u64,
    /// `W`; only its low `w` bits are committed.
    pub advice: u64,
    /// The native position `k` (`PosLo`/`PosHi`), in `[0, 64)` on a trace.
    pub position: u8,
    pub zero_divisor: bool,
    pub overflow: bool,
    pub keys_differ: bool,
}

impl Record {
    pub(super) fn word(&self, word: RecordWord) -> u64 {
        match word {
            RecordWord::Rs1 => self.rs1,
            RecordWord::Rs2 => self.rs2,
            RecordWord::Rd => self.rd,
            RecordWord::Advice => self.advice,
        }
    }

    pub(super) fn flag(&self, flag: RecordFlag) -> bool {
        match flag {
            RecordFlag::ZeroDivisor => self.zero_divisor,
            RecordFlag::Overflow => self.overflow,
            RecordFlag::KeysDiffer => self.keys_differ,
        }
    }

    /// Writes the record's trace fields into its `ADVICE` cycle's source
    /// parts: `k` as `Pos` and each flag in [`RecordFlag::field`].
    #[inline]
    pub fn write_trace_fields(&self, parts: &mut SourceParts) {
        parts.pos = self.position;
        for flag in RecordFlag::ALL {
            *flag.field(parts) = self.flag(flag);
        }
    }
}

/// One of the eight shapes: one main equation and its guards, at any
/// width `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// `A*B = O + m*W`, `W` the missing high half.
    Mul,
    /// `A*B = W + m*O`, `W` the missing low half.
    Mulhu,
    /// `a*b = W + m*o`.
    Mulh,
    /// `a*B = W + m*o`.
    Mulhsu,
    /// `B*Q = A - R` with `Q = O`, `R = W`; guard `z*(Q-(m-1)) = 0`.
    Divu,
    /// `B*Q = A - R` with `Q = W`, `R = O`; guard `z*(Q-(m-1)) = 0`.
    Remu,
    /// `b*q = a - U(C_(s_A)(W)) + (m-1)s_A + m*o` with `W = |r|`; guards
    /// `z*B = 0`, `z*(O-(m-1)) = 0`, `o*(b+1) = 0`.
    Div,
    /// `V*Q = U - T` over magnitudes with `W` packing `Q` and the gap `G`;
    /// guards `(1-z)(V-T-1) = G`, `z*V = 0`, `(s_R-s_A)*T = 0`.
    Rem,
}

impl Shape {
    /// The honest record of this shape at `width` on source words `rs1`,
    /// `rs2`: the ISA destination word, its advice word and trace fields.
    #[inline]
    pub fn encode(self, width: Width, rs1: u64, rs2: u64) -> Record {
        super::encoding::encode(self, width, rs1, rs2)
    }

    /// The class of this shape at `width`.
    pub fn class(self, width: Width) -> Result<IntegerClass, ClassError> {
        let w = width.bits();
        let word = |view| LinearForm::slice(view, 0, w);
        let bit = |view, b| LinearForm::slice(view, b, 1);
        let signed = |view| word(view) - bit(view, w - 1).shl(w);
        let low = |view| {
            if w > 1 {
                LinearForm::slice(view, 0, w - 1)
            } else {
                LinearForm::default()
            }
        };
        let magnitude = |view| low(view) + bit(view, w - 1);
        let one = || LinearForm::constant(1, 0);
        let m_minus_one = || LinearForm::constant(1, w) - one();
        let zero = LinearForm::default;
        let sign_extension = (w < u64::BITS).then_some(SignExtension { sign_bit: w - 1 });
        let words = [
            ViewKind::Word(RecordWord::Rs1),
            ViewKind::Word(RecordWord::Rs2),
            ViewKind::Word(RecordWord::Rd),
            ViewKind::Word(RecordWord::Advice),
        ];
        let (a, b, o, advice) = (0, 1, 2, 3);
        let product = |main| IntegerClass::new(width, &words, vec![main], None, sign_extension);
        match self {
            Self::Mul => product(Equation::rank_one(
                word(a),
                word(b),
                word(o) + word(advice).shl(w),
            )),
            Self::Mulhu => product(Equation::rank_one(
                word(a),
                word(b),
                word(advice) + word(o).shl(w),
            )),
            Self::Mulh => product(Equation::rank_one(
                signed(a),
                signed(b),
                word(advice) + signed(o).shl(w),
            )),
            Self::Mulhsu => product(Equation::rank_one(
                signed(a),
                word(b),
                word(advice) + signed(o).shl(w),
            )),
            Self::Divu | Self::Remu => {
                let z = 4;
                let (quotient, remainder) = if self == Self::Divu {
                    (o, advice)
                } else {
                    (advice, o)
                };
                let left = if self == Self::Divu {
                    RecordWord::Advice
                } else {
                    RecordWord::Rd
                };
                IntegerClass::new(
                    width,
                    &[
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                        ViewKind::Flag(RecordFlag::ZeroDivisor),
                    ],
                    vec![
                        Equation::rank_one(word(b), word(quotient), word(a) - word(remainder)),
                        Equation::rank_one(bit(z, 0), word(quotient) - m_minus_one(), zero()),
                    ],
                    Some(Comparison {
                        left: Key::Word(left),
                        right: Key::Word(RecordWord::Rs2),
                        target: LessThan::Divisor,
                    }),
                    sign_extension,
                )
            }
            Self::Div => {
                let (z, overflow) = (4, 5);
                let sign_a = || bit(a, w - 1);
                IntegerClass::new(
                    width,
                    &[
                        words[0],
                        words[1],
                        words[2],
                        ViewKind::Complement {
                            word: RecordWord::Advice,
                            sign: RecordWord::Rs1,
                        },
                        ViewKind::Flag(RecordFlag::ZeroDivisor),
                        ViewKind::Flag(RecordFlag::Overflow),
                    ],
                    vec![
                        Equation::rank_one(
                            signed(b),
                            signed(o),
                            signed(a) - word(advice) + sign_a().shl(w) - sign_a()
                                + bit(overflow, 0).shl(w),
                        ),
                        Equation::rank_one(bit(z, 0), word(b), zero()),
                        Equation::rank_one(bit(z, 0), word(o) - m_minus_one(), zero()),
                        Equation::rank_one(bit(overflow, 0), signed(b) + one(), zero()),
                    ],
                    Some(Comparison {
                        left: Key::Word(RecordWord::Advice),
                        right: Key::Complement {
                            word: RecordWord::Rs2,
                            sign: RecordWord::Rs2,
                        },
                        target: LessThan::SignedDivisor,
                    }),
                    sign_extension,
                )
            }
            Self::Rem => {
                let (fa, fb, fr, quotient, gap) = (0, 1, 2, 3, 4);
                let (u, v, t) = (|| magnitude(fa), || magnitude(fb), || magnitude(fr));
                let z = || bit(gap, w - 1);
                IntegerClass::new(
                    width,
                    &[
                        ViewKind::Tagged(RecordWord::Rs1),
                        ViewKind::Tagged(RecordWord::Rs2),
                        ViewKind::Tagged(RecordWord::Rd),
                        ViewKind::Quotient,
                        ViewKind::GapWithZero,
                    ],
                    vec![
                        Equation::rank_one(v(), word(quotient), u() - t()),
                        Equation::rank_one(one() - z(), v() - t() - one(), low(gap)),
                        Equation::rank_one(z(), v(), zero()),
                        Equation::rank_one(bit(fr, w - 1) - bit(fa, w - 1), t(), zero()),
                    ],
                    None,
                    sign_extension,
                )
            }
        }
    }
}

/// An RV64M instruction, in program-digest opcode order (`64 + i`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MOpcode {
    MUL,
    MULH,
    MULHSU,
    MULHU,
    DIV,
    DIVU,
    REM,
    REMU,
    MULW,
    DIVW,
    DIVUW,
    REMW,
    REMUW,
}

static CATALOG: [OnceLock<IntegerClass>; MOpcode::ALL.len()] =
    [const { OnceLock::new() }; MOpcode::ALL.len()];

impl MOpcode {
    pub const ALL: [Self; 13] = [
        Self::MUL,
        Self::MULH,
        Self::MULHSU,
        Self::MULHU,
        Self::DIV,
        Self::DIVU,
        Self::REM,
        Self::REMU,
        Self::MULW,
        Self::DIVW,
        Self::DIVUW,
        Self::REMW,
        Self::REMUW,
    ];

    pub const fn shape(self) -> Shape {
        match self {
            Self::MUL | Self::MULW => Shape::Mul,
            Self::MULH => Shape::Mulh,
            Self::MULHSU => Shape::Mulhsu,
            Self::MULHU => Shape::Mulhu,
            Self::DIV | Self::DIVW => Shape::Div,
            Self::DIVU | Self::DIVUW => Shape::Divu,
            Self::REM | Self::REMW => Shape::Rem,
            Self::REMU | Self::REMUW => Shape::Remu,
        }
    }

    /// `w = 32` for the five word instructions, `64` otherwise.
    pub const fn width(self) -> Width {
        match self {
            Self::MULW | Self::DIVW | Self::DIVUW | Self::REMW | Self::REMUW => Width::WORD,
            Self::MUL
            | Self::MULH
            | Self::MULHSU
            | Self::MULHU
            | Self::DIV
            | Self::DIVU
            | Self::REM
            | Self::REMU => Width::DOUBLEWORD,
        }
    }

    pub const fn source_kind(self) -> Kind {
        match self {
            Self::MUL => Kind::MUL,
            Self::MULH => Kind::MULH,
            Self::MULHSU => Kind::MULHSU,
            Self::MULHU => Kind::MULHU,
            Self::DIV => Kind::DIV,
            Self::DIVU => Kind::DIVU,
            Self::REM => Kind::REM,
            Self::REMU => Kind::REMU,
            Self::MULW => Kind::MULW,
            Self::DIVW => Kind::DIVW,
            Self::DIVUW => Kind::DIVUW,
            Self::REMW => Kind::REMW,
            Self::REMUW => Kind::REMUW,
        }
    }

    /// The instruction of an `ADVICE` row's mode. Only `ADVICE` rows carry a
    /// mode, so a discarded destination `rd = x0` has no record.
    #[inline]
    pub const fn from_mode(mode: Mode) -> Option<Self> {
        match mode {
            Mode::Mul(opcode) => Some(opcode),
            Mode::Gf(_) | Mode::Cl(_) => None,
        }
    }

    /// Whether the instruction is in the direct multiply family (precompile
    /// family 3) rather than the general one (family 5).
    pub const fn direct(self) -> bool {
        matches!(self, Self::MUL | Self::MULHU | Self::MULW)
    }

    /// The instruction's catalog class.
    #[expect(
        clippy::expect_used,
        reason = "the catalog is constant data; the catalog tests build every class"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the catalog holds one class per variant, in declaration (ALL) order"
    )]
    pub fn class(self) -> &'static IntegerClass {
        CATALOG[self as usize]
            .get_or_init(|| self.shape().class(self.width()).expect("valid M class"))
    }

    /// The honest record of this instruction on source words `rs1`, `rs2`.
    #[inline]
    pub fn encode(self, rs1: u64, rs2: u64) -> Record {
        self.shape().encode(self.width(), rs1, rs2)
    }

    /// The class's public padding record. It is the honest record
    /// on zero operands, so every class equation and sparse check holds on
    /// padding without a live factor.
    pub fn dummy(self) -> Record {
        self.encode(0, 0)
    }
}
