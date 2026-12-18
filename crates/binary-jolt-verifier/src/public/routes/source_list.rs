//! Router source lists: the words, committed columns and selector factors a router reads.

use crate::ids::Router;
use crate::points::PointsError;
use binary_jolt_arith::{Configuration, KindSelector, Layout};
use std::ops::Range;

/// A named word in a router's source list; `One` has only bit zero set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceWord {
    Rs1Value,
    Rs2Value,
    RdPreValue,
    RamReadValue,
    NextPC,
    Inc,
    Imm,
    FallThroughPC,
    PCPlusImm,
    PC,
    One,
    PrevAddress,
    PrevFT2,
}

/// Selector digits in least-significant-factor order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    Variant,
    Pos(u8),
    ShiftKind,
    AccessKind,
    KeyKind,
    Branch,
    ShouldBranch,
}

/// Width of a named selector factor, shared by the slot layout, tensor generation and shapes.
pub const fn factor_bits(
    factor: Factor,
    configuration: Configuration,
) -> Result<usize, PointsError> {
    let [low, high] = Layout::POS_RA;
    Ok(match factor {
        Factor::Variant => configuration.selector_bits(),
        Factor::Pos(0) => low.bits() as usize,
        Factor::Pos(1) => high.bits() as usize,
        Factor::Pos(index) => {
            return Err(PointsError::Index {
                index: index as usize,
                variables: 1,
            })
        }
        Factor::ShiftKind => KindSelector::Shift.bits(),
        Factor::AccessKind => KindSelector::Access.bits(),
        Factor::KeyKind => KindSelector::Key.bits(),
        Factor::Branch => KindSelector::Branch.bits(),
        Factor::ShouldBranch => 0,
    })
}

/// `Variant` source index of `Bits` column `y`: words 8–11 hold the
/// `Bits` columns, word 8 being `Inc` (columns 0–63), in every configuration.
pub const VARIANT_BITS_SOURCE: usize = 512;
/// `Variant` source index of the constant 1: word 12, bit 0, in every configuration.
pub const VARIANT_ONE_SOURCE: usize = 768;
/// Variant scalar sources for StraddleLoad and StraddleStore, respectively.
pub const VARIANT_COUNT_SOURCES: [usize; 2] = [64 * 13, 64 * 14];
const _: () = assert!(VARIANT_BITS_SOURCE == 64 * 8 && VARIANT_ONE_SOURCE == 64 * 12);

/// A router's source list. `words[n]` is source word `n`. For `Variant`, the `Bits`
/// columns `committed` (from `Layout::variant_columns()`) are read at source index
/// `VARIANT_BITS_SOURCE + y`, and the constant is at `VARIANT_ONE_SOURCE`.
/// A source list without committed columns represents constants through `words`.
#[derive(Clone, Debug)]
pub struct SourceList {
    pub words: &'static [SourceWord],
    pub committed: Option<Range<usize>>,
    pub factors: &'static [Factor],
}

impl SourceList {
    /// Source word of `word`, if the list reads it.
    pub fn word_index(&self, word: SourceWord) -> Option<usize> {
        self.words.iter().position(|entry| *entry == word)
    }

    /// Source index of committed `Bits` column `column`.
    pub fn committed_source(&self, column: usize) -> Result<usize, PointsError> {
        match &self.committed {
            Some(range) if range.contains(&column) && column < 256 => {
                Ok(VARIANT_BITS_SOURCE + column)
            }
            _ => Err(PointsError::MissingColumn { column }),
        }
    }

    /// Source index of the constant 1.
    pub fn one_source(&self) -> Result<usize, PointsError> {
        match self.committed {
            Some(_) => Ok(VARIANT_ONE_SOURCE),
            None => self
                .word_index(SourceWord::One)
                .map(|word| 64 * word)
                .ok_or(PointsError::MissingColumn { column: 0 }),
        }
    }
}

/// The shared source and selector geometry used by tensor generation and proving.
pub fn source_list(router: Router, layout: &Layout, straddle_load: bool) -> SourceList {
    SourceList {
        words: source_words_for(router, straddle_load),
        committed: (router == Router::Variant).then(|| layout.variant_columns()),
        factors: source_factors(router),
    }
}

pub(super) const fn source_words_for(router: Router, straddle_load: bool) -> &'static [SourceWord] {
    match router {
        Router::Variant => &[
            SourceWord::Rs1Value,
            SourceWord::Rs2Value,
            SourceWord::RdPreValue,
            SourceWord::Imm,
            SourceWord::FallThroughPC,
            SourceWord::PCPlusImm,
            SourceWord::PC,
            SourceWord::NextPC,
            SourceWord::Inc,
        ],
        Router::Shift => &[SourceWord::Rs2Value],
        Router::Memory if straddle_load => &[
            SourceWord::RamReadValue,
            SourceWord::RdPreValue,
            SourceWord::Inc,
        ],
        Router::Memory => &[SourceWord::RamReadValue, SourceWord::RdPreValue],
        Router::Compare => &[
            SourceWord::Rs1Value,
            SourceWord::Rs2Value,
            SourceWord::Imm,
            SourceWord::One,
        ],
        Router::Branch => &[SourceWord::FallThroughPC, SourceWord::PCPlusImm],
    }
}

pub(super) const fn source_factors(router: Router) -> &'static [Factor] {
    match router {
        Router::Variant => &[Factor::Variant],
        Router::Shift => &[Factor::Pos(0), Factor::Pos(1), Factor::ShiftKind],
        Router::Memory => &[Factor::Pos(0), Factor::AccessKind],
        Router::Compare => &[Factor::Pos(0), Factor::Pos(1), Factor::KeyKind],
        Router::Branch => &[Factor::Branch, Factor::ShouldBranch],
    }
}
