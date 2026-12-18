//! Logical bit views and the primitive source reads behind them.
//!
//! The integer PIOP queries logical bits. Each logical bit is either a
//! primitive record source bit, the H sum of two (a complemented bit
//! `C_s(X)[b] = X[b] + s`), or a bit of the packed signed-REM decoder. The
//! complement is linear over H and never an Fq XOR.

use super::{Record, Width};
use crate::decode::SourceParts;

/// A 64-bit word a record reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordWord {
    /// `A`, the rs1 source word at the pointed cycle.
    Rs1,
    /// `B`, the rs2 source word at the pointed cycle.
    Rs2,
    /// `O`, the post-write destination word `RdPreValue + Inc` in H.
    Rd,
    /// `W`, the committed advice word: the only new arithmetic commitment.
    Advice,
}

/// A trace flag the M checks reuse on `ADVICE` cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordFlag {
    /// `z`, stored in `ShouldBranch`.
    ZeroDivisor,
    /// `o`, the signed-DIV overflow flag, stored in `JalrLowBit`.
    Overflow,
    /// `K`, the comparison-difference flag, stored in `KeysDiffer`.
    KeysDiffer,
}

impl RecordFlag {
    pub const ALL: [Self; 3] = [Self::ZeroDivisor, Self::Overflow, Self::KeysDiffer];

    /// The trace field that stores this flag on an M record's `ADVICE` cycle
    /// The field keeps its original role on every other variant.
    #[inline]
    pub fn field(self, parts: &mut SourceParts) -> &mut bool {
        match self {
            Self::ZeroDivisor => &mut parts.should_branch,
            Self::Overflow => &mut parts.jalr_low_bit,
            Self::KeysDiffer => &mut parts.keys_differ,
        }
    }
}

/// One primitive source bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceBit {
    Word { word: RecordWord, bit: u32 },
    Flag(RecordFlag),
}

/// The H expression of one logical bit in primitive source bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BitRead {
    Source(SourceBit),
    /// The H sum of two source bits.
    Sum(SourceBit, SourceBit),
    /// Bit `bit` of `Q = floor(W / 2^k)` for the native position `k < w`,
    /// and zero for `k >= w` (`split_packed`).
    Quotient {
        bit: u32,
    },
    /// Bit `bit` of `G = W mod 2^k` for `k < w`, and zero for `k >= w`.
    Gap {
        bit: u32,
    },
}

impl BitRead {
    /// How many low advice bits this read can touch.
    fn advice_extent(self, width: Width) -> u32 {
        let source = |bit: SourceBit| match bit {
            SourceBit::Word {
                word: RecordWord::Advice,
                bit,
            } => bit + 1,
            SourceBit::Word {
                word: RecordWord::Rs1 | RecordWord::Rs2 | RecordWord::Rd,
                ..
            }
            | SourceBit::Flag(_) => 0,
        };
        match self {
            Self::Source(bit) => source(bit),
            Self::Sum(left, right) => source(left).max(source(right)),
            // `Q[b] = sum_(k<w) E_k W[b+k]` reads every advice bit at or above b.
            Self::Quotient { .. } => width.bits(),
            Self::Gap { bit } => bit + 1,
        }
    }
}

/// How a logical view is derived from the record's primitive sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    /// The low `w` bits of a word.
    Word(RecordWord),
    /// `C_s(X) = X xor ((m-1) s)` with `s` the sign bit of `sign`, so
    /// `(1-2s) X = U_w(C_s(X)) - (m-1) s` over the integers.
    Complement { word: RecordWord, sign: RecordWord },
    /// `F_X = X xor ((h-1) s_X)`: the low `w-1` bits are `C_(s_X)(X)` and the
    /// top bit is `s_X`, so `|x| = U_(w-1)(F_X low) + F_X top`.
    Tagged(RecordWord),
    /// One trace flag.
    Flag(RecordFlag),
    /// The packed signed-REM quotient magnitude `Q`.
    Quotient,
    /// The packed gap `G` in the low `w-1` bits and `z` in the top bit, which
    /// `G` leaves zero for every native position.
    GapWithZero,
}

impl ViewKind {
    pub fn width(self, width: Width) -> u32 {
        match self {
            Self::Flag(_) => 1,
            Self::Word(_)
            | Self::Complement { .. }
            | Self::Tagged(_)
            | Self::Quotient
            | Self::GapWithZero => width.bits(),
        }
    }

    /// The view's value on a Boolean record, its bit `b` at weight `2^b`.
    #[inline]
    pub fn value(self, width: Width, record: &Record) -> u64 {
        let complement =
            |word: u64, sign: bool, mask: u64| word ^ (mask & 0u64.wrapping_sub(u64::from(sign)));
        match self {
            Self::Word(word) => width.truncate(record.word(word)),
            Self::Complement { word, sign } => width.truncate(complement(
                record.word(word),
                width.sign(record.word(sign)),
                u64::MAX,
            )),
            Self::Tagged(word) => {
                let value = record.word(word);
                width.truncate(complement(value, width.sign(value), width.mask() >> 1))
            }
            Self::Flag(flag) => u64::from(record.flag(flag)),
            Self::Quotient => split_packed(width, record.advice, record.position).0,
            Self::GapWithZero => {
                split_packed(width, record.advice, record.position).1
                    | u64::from(record.zero_divisor) << width.sign_bit()
            }
        }
    }

    /// The exact H read behind logical bit `bit`, or `None` past the view.
    pub fn read(self, width: Width, bit: u32) -> Option<BitRead> {
        if bit >= self.width(width) {
            return None;
        }
        let at = |word, bit| SourceBit::Word { word, bit };
        let top = width.sign_bit();
        Some(match self {
            Self::Word(word) => BitRead::Source(at(word, bit)),
            Self::Complement { word, sign } => BitRead::Sum(at(word, bit), at(sign, top)),
            Self::Tagged(word) if bit == top => BitRead::Source(at(word, top)),
            Self::Tagged(word) => BitRead::Sum(at(word, bit), at(word, top)),
            Self::Flag(flag) => BitRead::Source(SourceBit::Flag(flag)),
            Self::Quotient => BitRead::Quotient { bit },
            Self::GapWithZero if bit == top => {
                BitRead::Source(SourceBit::Flag(RecordFlag::ZeroDivisor))
            }
            Self::GapWithZero => BitRead::Gap { bit },
        })
    }

    /// How many low advice bits the view reads.
    pub(super) fn advice_extent(self, width: Width) -> u32 {
        (0..self.width(width))
            .filter_map(|bit| self.read(width, bit))
            .map(|read| read.advice_extent(width))
            .max()
            .unwrap_or(0)
    }
}

/// A view placed in a class's logical record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct View {
    pub kind: ViewKind,
    /// The view's first logical bit in the record.
    pub offset: u32,
}

/// The packed signed-REM decoder: `(Q, G) =
/// (floor(W / 2^k), W mod 2^k)` over the low `w` advice bits for `k < w`, and
/// `(0, 0)` for every native position `k >= w`. The second case is part of
/// the witness relation, not an encoder shortcut: REMW's positions
/// `32 <= k < 64` decode to zero and admit only the ISA remainder.
#[inline]
pub(super) fn split_packed(width: Width, advice: u64, position: u8) -> (u64, u64) {
    let position = u32::from(position);
    if position >= width.bits() {
        return (0, 0);
    }
    let word = width.truncate(advice);
    (word >> position, word & ((1u64 << position) - 1))
}
