//! Symbolic support and aliasing of pointer reads after affine normalization.

use super::family::CarryKind;
use crate::stages::link::pointer::scalar::address_word;
use crate::stages::link::pointer::shifted::shifted_starts;
use crate::stages::link::pointer::PointerChunk;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Head { incoming: usize, outgoing: usize },
    Plain { mirrored: bool },
    Carry { kind: CarryKind, addend: usize },
    Address { addend: usize, delta: bool },
}

/// A read on one chunk. Each coefficient's equality atoms form at most two
/// arithmetic runs, including the zero digit subtracted on an affine layout.
#[derive(Clone, Copy)]
pub(super) struct Linear<'a> {
    descriptor: &'a PointerChunk,
    affine: bool,
    lanes: usize,
    kind: Kind,
}

#[derive(Clone, Copy)]
struct Run {
    first: usize,
    len: usize,
    stride: usize,
}

pub(super) fn linear(
    descriptor: &PointerChunk,
    affine: bool,
    lanes: usize,
    kind: Kind,
) -> Linear<'_> {
    Linear {
        descriptor,
        affine,
        lanes,
        kind,
    }
}

impl<'a> Linear<'a> {
    fn radix(self) -> usize {
        1 << self.descriptor.bits.len()
    }

    fn atoms(self, digit: usize) -> Run {
        let radix = self.radix();
        match self.kind {
            Kind::Head { incoming, outgoing } => {
                let (lane, low) =
                    shifted_starts(radix, digit, incoming, outgoing * radix).unwrap_or_default();
                Run {
                    first: lane * radix + low,
                    len: self
                        .lanes
                        .saturating_sub(lane)
                        .min(radix.saturating_sub(low)),
                    stride: radix + 1,
                }
            }
            Kind::Plain { mirrored, .. } => Run {
                first: if mirrored { digit ^ (radix - 1) } else { digit },
                len: self.lanes,
                stride: radix,
            },
            Kind::Carry { .. } | Kind::Address { .. } => Run {
                first: 0,
                len: 0,
                stride: 0,
            },
        }
    }

    #[inline(always)]
    pub(super) fn support(self) -> Support<'a> {
        let columns = &self.descriptor.columns;
        let zero = columns.start - usize::from(self.affine);
        let radix = self.radix();
        let start = columns.start;
        let end = columns.end;
        let (first, last) = match self.kind {
            Kind::Head {
                incoming,
                outgoing: 0,
            } => (start, if self.affine { end } else { end - incoming }),
            Kind::Head {
                incoming,
                outgoing: _,
            } => {
                if self.affine && self.atoms(0).len != 0 {
                    (start, end)
                } else {
                    (start.max(zero + radix + 1 - incoming - self.lanes), end)
                }
            }
            Kind::Carry {
                kind: CarryKind::Generate,
                addend,
            } => (start.max(zero + radix - addend), end),
            Kind::Carry {
                kind: CarryKind::Propagate,
                addend,
            } => {
                let sole = zero + radix - 1 - addend;
                if sole >= start {
                    (sole, sole + 1)
                } else {
                    (start, end)
                }
            }
            Kind::Address { delta: true, .. } if self.affine && radix == 2 => (start, start),
            Kind::Address {
                addend,
                delta: true,
            } if self.affine => {
                return Support::AddressDelta {
                    chunk: self.descriptor,
                    addend,
                };
            }
            Kind::Address {
                addend,
                delta: false,
            } if !self.affine => {
                return Support::Except {
                    columns: columns.clone(),
                    zero: zero + ((radix - addend) & (radix - 1)),
                };
            }
            Kind::Plain { .. } | Kind::Address { .. } => (start, end),
        };
        Support::Interval(first..last)
    }

    pub(super) fn is_constant(self) -> bool {
        self.support().is_empty()
    }

    /// Canonical class within a pointer digit. The only cross-read aliases
    /// are a carry at a singleton or full affine support, and normalized
    /// reads of the one committed column in an affine binary digit.
    pub(super) fn alias_index(self) -> Option<usize> {
        let radix = self.radix();
        if self.affine && radix == 2 {
            return match self.kind {
                Kind::Address { .. } => None,
                Kind::Plain { .. } | Kind::Carry { .. } => Some(0),
                Kind::Head { .. } => {
                    let atoms = |run: Run| {
                        (0..run.len).fold(0, |mask, i| mask | (1 << (run.first + i * run.stride)))
                    };
                    let mask = atoms(self.atoms(0)) | atoms(self.atoms(1));
                    let full = (1 << (radix * self.lanes)) - 1;
                    Some(if mask == full { 0 } else { mask })
                }
            };
        }
        match self.kind {
            Kind::Carry {
                kind: CarryKind::Generate,
                addend: 1,
            }
            | Kind::Carry {
                kind: CarryKind::Propagate,
                addend: 0,
            } => Some(0),
            Kind::Carry { addend, .. } if self.affine && addend == radix - 1 => Some(1),
            Kind::Head { .. } | Kind::Plain { .. } | Kind::Address { .. } | Kind::Carry { .. } => {
                None
            }
        }
    }
}

pub(super) enum Support<'a> {
    Interval(Range<usize>),
    Except {
        columns: Range<usize>,
        zero: usize,
    },
    AddressDelta {
        chunk: &'a PointerChunk,
        addend: usize,
    },
}

impl Support<'_> {
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Interval(range) => range.is_empty(),
            Self::Except { .. } | Self::AddressDelta { .. } => false,
        }
    }

    #[inline(always)]
    pub(super) fn hits(&self, run: &Range<usize>) -> bool {
        let (columns, excluded) = match self {
            Self::Interval(columns) => (columns, None),
            Self::Except { columns, zero } => (columns, Some(*zero)),
            Self::AddressDelta { chunk, addend } => {
                let start = run.start.max(chunk.columns.start);
                let end = run.end.min(chunk.columns.end);
                if end <= start {
                    return false;
                }
                // Every odd digit changes the parity of the sum. Its carry
                // delta then differs from that of the affine zero digit.
                if end - start > 1 {
                    return true;
                }
                let digit = start - chunk.columns.start + 1;
                return address_word(chunk, *addend, digit, true)
                    != address_word(chunk, *addend, 0, true);
            }
        };
        let start = run.start.max(columns.start);
        let end = run.end.min(columns.end);
        start < end && (end - start > 1 || excluded != Some(start))
    }
}
