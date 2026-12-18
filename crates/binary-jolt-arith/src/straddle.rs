//! The scalar straddle catalogue of `docs/book/src/04-families.md`: the
//! (kind, offset) pairs whose access crosses a word boundary, their
//! StraddleLoad and StraddleStore class order, kind codes and width-class
//! low-Pos masks, and the record geometry of the two families.

use crate::variant::AccessKind;
use crate::{Addon, Configuration, FamilyKind, Variant};
use binary_jolt_isa::PortWords;
use jolt_riscv::SourceInstructionKind as Kind;

mod geometry;
pub use geometry::{size_byte, Segment, WORDS};

/// Legacy trace-log row counts for loads, loads to x0, and stores, indexed by log2(width).
pub const LEGACY_STRADDLE_ROWS: [[u8; 4]; 3] = [[0, 7, 13, 12], [0, 4, 4, 4], [0, 7, 11, 19]];

/// One fused straddle at adapted `cycle`. `words` starts at the aligned low
/// word's byte address with `pre_words = [low, high]`; `xor_deltas` is
/// `Some([low, high])` exactly for a store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddleCycle {
    pub cycle: usize,
    pub pair: Pair,
    pub words: PortWords,
}

/// A scalar access kind at a low byte offset whose last byte lies in the next word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub kind: AccessKind,
    pub offset: u8,
}

/// Zicclsm distinguishes loads to x0 from loads that write a result.
pub fn source_kind(kind: Kind, rd: u8) -> Option<AccessKind> {
    let (variant, _) = Variant::source(kind)?;
    let variant = if rd == 0 {
        variant.with_rd_x0()
    } else {
        variant
    };
    variant
        .line_for(Configuration::RV64I.with(Addon::Zicclsm))
        .access?
        .kind
}

#[inline]
const fn crosses(width: u8, offset: u8) -> bool {
    offset < 8 && offset + width > 8
}

/// Whether a scalar access of `kind` at byte `offset` crosses into the next
/// word.
#[inline]
pub const fn straddles(kind: AccessKind, offset: u8) -> bool {
    crosses(kind.width(), offset)
}

/// Whether `kind` straddles at some offset; offset 7 is the widest overhang.
#[inline]
pub const fn can_straddle(kind: AccessKind) -> bool {
    straddles(kind, 7)
}

/// The offsets at which an access of `width` bytes straddles, as a bit mask
/// over the low Pos digit: `P_2 = {7}`, `P_4 = {5,6,7}`, `P_8 = {1,…,7}`.
pub const fn low_pos_mask(width: u8) -> u8 {
    let mut mask = 0;
    let mut offset = 0;
    while offset < 8 {
        if crosses(width, offset) {
            mask |= 1 << offset;
        }
        offset += 1;
    }
    mask
}

/// The low Pos digits that cross a word boundary, in ascending order.
#[inline]
pub fn crossing_digits(width: u8) -> impl Iterator<Item = u8> {
    // The crossing digits form a suffix of the low Pos digit range.
    let first = low_pos_mask(width).trailing_zeros() as u8;
    first..8
}

/// The straddling width classes, in coverage order.
pub const WIDTHS: [u8; 3] = [2, 4, 8];

/// The two record families, in descriptor order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    StraddleLoad,
    StraddleStore,
}

const LOAD_KINDS: [AccessKind; 8] = [
    AccessKind::LH,
    AccessKind::LHU,
    AccessKind::LW,
    AccessKind::LWU,
    AccessKind::LD,
    AccessKind::LOAD2_X0,
    AccessKind::LOAD4_X0,
    AccessKind::LOAD8_X0,
];
const STORE_KINDS: [AccessKind; 3] = [AccessKind::SH, AccessKind::SW, AccessKind::SD];
const LOAD_PAIRS: [Pair; 26] = pairs(&LOAD_KINDS);
const STORE_PAIRS: [Pair; 11] = pairs(&STORE_KINDS);

#[expect(
    clippy::indexing_slicing,
    reason = "evaluated only in constants, where the final count check pins every index"
)]
const fn pairs<const N: usize>(kinds: &[AccessKind]) -> [Pair; N] {
    let mut pairs = [Pair {
        kind: AccessKind::LB,
        offset: 0,
    }; N];
    let mut count = 0;
    let mut rest = kinds;
    while let [kind, tail @ ..] = rest {
        let mut offset = 0;
        while offset < 8 {
            if straddles(*kind, offset) {
                pairs[count] = Pair {
                    kind: *kind,
                    offset,
                };
                count += 1;
            }
            offset += 1;
        }
        rest = tail;
    }
    assert!(count == N);
    pairs
}

impl Family {
    pub const fn ram_port_id(self) -> usize {
        256 * self.kind() as usize
    }

    pub const ALL: [Self; 2] = [Self::StraddleLoad, Self::StraddleStore];

    /// Descriptor family kind.
    pub const fn kind(self) -> u16 {
        match self {
            Self::StraddleLoad => FamilyKind::StraddleLoad.code(),
            Self::StraddleStore => FamilyKind::StraddleStore.code(),
        }
    }

    /// Access kinds in catalogue order.
    pub const fn kinds(self) -> &'static [AccessKind] {
        match self {
            Self::StraddleLoad => &LOAD_KINDS,
            Self::StraddleStore => &STORE_KINDS,
        }
    }

    /// Straddling pairs in class order: kinds in catalogue order, each with
    /// offsets `9−w … 7` ascending. A pair's position is its class index.
    pub const fn pairs(self) -> &'static [Pair] {
        match self {
            Self::StraddleLoad => &LOAD_PAIRS,
            Self::StraddleStore => &STORE_PAIRS,
        }
    }
}

/// The kind code `c_k`: 1–11 over StraddleLoad then StraddleStore
/// kinds in catalogue order; `None` for kinds that never straddle.
#[inline]
pub fn kind_code(kind: AccessKind) -> Option<u8> {
    Family::ALL
        .into_iter()
        .flat_map(Family::kinds)
        .position(|&candidate| candidate == kind)
        .and_then(|index| u8::try_from(index + 1).ok())
}
