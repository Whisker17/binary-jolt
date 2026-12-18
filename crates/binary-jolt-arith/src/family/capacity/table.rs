//! Physical pieces and the public suffix of one positive-capacity record table.

use super::{ranges, CapacityError, RecordEntry};
use crate::family::pointer::packed::{RecordCellError, RecordRects};
use crate::family::segments::Rect;
use jolt_field::F128;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordTable {
    ranks: u32,
}

/// Source coordinates for a rectangle, before selecting its destination.
/// Column and rank indices are relative to one logical segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordPiece {
    offset: u64,
    log_width: u32,
    first: u64,
    log_records: u32,
}

impl RecordPiece {
    pub fn offset(self) -> u64 {
        self.offset
    }

    pub fn log_width(self) -> u32 {
        self.log_width
    }

    pub fn first(self) -> u64 {
        self.first
    }

    pub fn log_records(self) -> u32 {
        self.log_records
    }

    pub fn exponent(self) -> u32 {
        self.log_width + self.log_records
    }

    pub fn columns(self) -> Range<u64> {
        self.offset..self.offset + (1 << self.log_width)
    }

    pub fn records(self) -> Range<u64> {
        self.first..self.first + (1 << self.log_records)
    }
}

impl RecordEntry {
    /// The class-local table. M commitment uses the shared placement instead.
    pub fn table(self) -> RecordTable {
        RecordTable {
            ranks: self.capacity(),
        }
    }
}

impl RecordTable {
    pub fn new(ranks: u32) -> Result<Self, CapacityError> {
        if ranks == 0 {
            return Err(CapacityError::Zero);
        }
        Ok(Self { ranks })
    }

    pub fn ranks(self) -> u32 {
        self.ranks
    }

    /// Number of record coordinates, including the public suffix.
    pub fn log_records(self) -> u32 {
        (self.ranks - 1).bit_width()
    }

    pub fn virtual_suffix(self) -> Range<u64> {
        u64::from(self.ranks)..1u64 << self.log_records()
    }

    /// (First record, log height) for each physical rank span.
    pub fn rank_spans(self) -> impl Iterator<Item = (u64, u32)> {
        ranges(u64::from(self.ranks))
    }

    /// Source coordinates for writers, claims and openings, in allocator order.
    pub fn pieces(self, width: u32) -> impl Iterator<Item = RecordPiece> {
        pieces(u64::from(width), u64::from(self.ranks))
    }

    /// Number of rectangles to reserve for one group before batching reads.
    pub fn piece_count(self, width: u32) -> usize {
        (self.ranks.count_ones() * width.count_ones()) as usize
    }

    /// Allocator inputs for one column group, column spans outermost.
    pub fn exponents(self, width: u32) -> impl Iterator<Item = u32> {
        self.pieces(width).map(RecordPiece::exponent)
    }

    /// Bind a group in allocator order. Check the complete destination list
    /// with [`Rect::valid_set`] when importing an image of multiple groups.
    pub fn rects(
        self,
        width: u32,
        rects: &[Rect],
        log_rows: usize,
    ) -> Result<RecordRects, RecordCellError> {
        if width == 0 || rects.len() != self.piece_count(width) || !Rect::valid_set(rects, log_rows)
        {
            return Err(RecordCellError::Rectangle);
        }
        RecordRects::new(rects, u64::from(self.ranks), u64::from(width))
    }

    /// Extend a column by its public dead value before taking products.
    /// The callback evaluates one stored span at the low coordinates.
    /// Each high-coordinate prefix is accumulated once, from the top bit down.
    pub fn evaluate_column(
        self,
        point: &[F128],
        dead: F128,
        mut read: impl FnMut(u64, &[F128]) -> Option<F128>,
    ) -> Option<F128> {
        if point.len() != self.log_records() as usize {
            return None;
        }
        if self.ranks.is_power_of_two() {
            return read(0, point);
        }
        let one = F128::from_raw(1);
        let mut prefix = one;
        let mut value = dead;
        let mut remaining = point;
        for (first, log) in self.rank_spans() {
            let (low, high) = remaining.split_at_checked(log as usize)?;
            let (&bit, zeros) = high.split_first()?;
            for &x in zeros {
                prefix *= one + x;
            }
            value += prefix * (one + bit) * (read(first, low)? + dead);
            prefix *= bit;
            remaining = low;
        }
        Some(value)
    }
}

pub(crate) fn piece_exponents(width: u64, ranks: u64) -> impl Iterator<Item = u32> {
    pieces(width, ranks).map(RecordPiece::exponent)
}

pub(crate) fn pieces(width: u64, ranks: u64) -> impl Iterator<Item = RecordPiece> {
    ranges(width).flat_map(move |(offset, log_width)| {
        ranges(ranks).map(move |(first, log_records)| RecordPiece {
            offset,
            log_width,
            first,
            log_records,
        })
    })
}
