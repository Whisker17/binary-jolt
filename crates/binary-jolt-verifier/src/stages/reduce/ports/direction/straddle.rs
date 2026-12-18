//! One two-word RAM port shared by every public class of a scalar family.

use super::{Direction, FamilyLowering, Increment, PortLowering, WordForm, WordSource};
use binary_jolt_arith::straddle::{Family, Pair, WORDS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StraddlePort {
    store: bool,
}

impl StraddlePort {
    pub(super) fn direction(self) -> Direction {
        if self.store {
            Direction::ReadWrite
        } else {
            Direction::Read
        }
    }

    /// A store's committed word pair.
    pub(super) fn delta(self) -> Option<WordForm> {
        self.store.then_some(WordForm {
            source: WordSource::Delta(0),
            first: 0,
            words: WORDS,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Straddle {
    family: Family,
    pub(super) port: PortLowering,
}

impl FamilyLowering {
    /// The fixed lowering of `family`: one port of capacity two.
    pub fn straddle(family: Family) -> Self {
        let store = family == Family::StraddleStore;
        let port = PortLowering {
            words: WORDS,
            increment: store.then_some(Increment::Stored),
            straddle: Some(StraddlePort { store }),
            ..PortLowering::UNUSED
        };
        Self {
            flavours: Vec::new(),
            capacities: vec![WORDS],
            straddle: Some(Straddle { family, port }),
        }
    }

    /// The straddle family this lowers, if any.
    pub fn straddle_family(&self) -> Option<Family> {
        self.straddle.as_ref().map(|straddle| straddle.family)
    }

    /// The pairs of a straddle family in catalogue order; empty for any other.
    pub fn pairs(&self) -> &'static [Pair] {
        self.straddle_family().map_or(&[], Family::pairs)
    }

    /// Only flag-selected families need committed selectors.
    pub fn flags(&self) -> usize {
        self.flavours.len()
    }

    pub(super) fn straddle_active(&self) -> impl Iterator<Item = (usize, usize, &PortLowering)> {
        self.straddle.iter().map(|straddle| (0, 0, &straddle.port))
    }
}
