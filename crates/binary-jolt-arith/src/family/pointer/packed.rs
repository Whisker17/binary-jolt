//! Packed indicator coordinates and bounded balanced-pointer choices.

use super::{Pointer, PointerError, MAX_CHUNK_BITS};
use crate::family::capacity::{pieces, ranges};
use crate::family::segments::{Rect, MAX_LOG_ROWS};
use crate::layout::balanced_partition;
use crate::{TraceExponent, MAX_CHUNKS};
use std::ops::Range;
use thiserror::Error;

/// Most indicator cells a packed pointer reserves per record.
pub(in crate::family) const POINTER_CELL_CAP: usize = 512;

/// `(chunks, cells per record)` of the balanced pointers that no other admitted
/// pointer matches or beats in both, by increasing cell count.
pub(in crate::family) fn pareto_pointer_frontier(
    log_t: TraceExponent,
) -> Result<Vec<(u8, u16)>, PointerError> {
    let log_t = u32::from(log_t.get());
    let mut frontier = Vec::new();
    let mut least_cells = POINTER_CELL_CAP + 1;
    for chunks in 1..=MAX_CHUNKS.min(log_t as usize) {
        let Some((narrow, wider)) = balanced_partition(log_t as usize, chunks) else {
            continue;
        };
        if narrow + usize::from(wider != 0) > MAX_CHUNK_BITS as usize {
            continue;
        }
        let digit = 1 << narrow;
        let cells = chunks * (digit - 1) + wider * digit;
        // An earlier chunk count dominates every point at or above its cell count.
        if cells < least_cells {
            frontier.push((chunks as u8, cells as u16));
            least_cells = cells;
        }
    }
    frontier.reverse();
    if frontier.is_empty() {
        return Err(PointerError::Chunks { log_t, chunks: 0 });
    }
    Ok(frontier)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum RecordCellError {
    #[error("packed pointer has no chunk {chunk}")]
    Chunk { chunk: usize },
    #[error("digit {digit} does not fit packed pointer chunk {chunk}")]
    Digit { chunk: usize, digit: u32 },
    #[error("record rectangle has invalid size")]
    Rectangle,
    #[error("no record rectangle holds record {record}")]
    Record { record: u64 },
}

impl Pointer {
    /// Each chunk's record-local offset and bit width, in digit order.
    pub fn packed_chunks(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.widths().iter().scan(0, |offset, &width| {
            let start = *offset;
            *offset += (1usize << width) - 1;
            Some((start, width))
        })
    }

    /// The indicator rectangles of the canonical allocator for ranks `[0, ranks)`:
    /// one per aligned span of the committed cells and of the ranks.
    pub fn pointer_rects(
        &self,
        rects: &[Rect],
        ranks: u64,
    ) -> Result<RecordRects, RecordCellError> {
        RecordRects::new(rects, ranks, self.committed_bits() as u64)
    }

    /// The span rectangles with each chunk's offset, computed once per placement.
    pub fn packed_rect(&self, rects: &RecordRects) -> PackedRect {
        PackedRect {
            rects: rects.clone(),
            offsets: self
                .packed_chunks()
                .map(|(offset, _)| offset as u64)
                .collect(),
        }
    }

    /// The indicator's cell in the canonical span rectangles. Digit zero is virtual.
    pub fn packed_cell(
        &self,
        rects: &RecordRects,
        record: u64,
        chunk: usize,
        digit: u32,
    ) -> Result<Option<(usize, u64)>, RecordCellError> {
        let (offset, width) = self
            .packed_chunks()
            .nth(chunk)
            .ok_or(RecordCellError::Chunk { chunk })?;
        if digit >= 1 << width {
            return Err(RecordCellError::Digit { chunk, digit });
        }
        digit
            .checked_sub(1)
            .map(|index| rects.cell(record, offset as u64 + u64::from(index)))
            .transpose()
    }
}

/// One aligned rectangle of record cells: rank `first + i`, `i < 2^log_records`,
/// keeps its record-local cells `offset + j`, `j < 2^log_width`, at rectangle
/// cell `2^log_width i + j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordSpan {
    pub rect: Rect,
    pub first: u64,
    pub log_records: u32,
    pub offset: u64,
    pub log_width: u32,
}

// The highest differing bit selects a span. Each higher set bit
// in the bound contributes one preceding span.
fn span_index(bound: u64, x: u64) -> u32 {
    bound
        .checked_shr((bound ^ x).bit_width())
        .unwrap_or(0)
        .count_ones()
}

impl RecordSpan {
    /// Locate one power-of-two word without materializing the other spans.
    pub(crate) fn word(rects: &[Rect], ranks: u64, log_width: u32, rank: u64) -> Option<Self> {
        if rank >= ranks {
            return None;
        }
        let log_records = (ranks ^ rank).ilog2();
        let first = rank >> log_records << log_records;
        Some(Self {
            rect: *rects.get(span_index(ranks, rank) as usize)?,
            first,
            log_records,
            offset: 0,
            log_width,
        })
    }

    /// The ranks this rectangle holds.
    pub fn records(&self) -> Range<u64> {
        self.first..self.first + (1 << self.log_records)
    }
}

/// The rectangles of one record table on the ranks `[0, R)` with cells: for
/// each aligned span of the record-local cells, widest first, one rectangle per
/// aligned span of the ranks, widest first. Together they reserve exactly `R`
/// times the cells per record; ranks at and above `R` have no cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordRects {
    spans: Vec<RecordSpan>,
    ranks: u64,
    width: u64,
}

impl RecordRects {
    /// Pair the allocator's rectangles with the exact source partition.
    pub(crate) fn new(rects: &[Rect], ranks: u64, width: u64) -> Result<Self, RecordCellError> {
        if rects.len() != (ranks.count_ones() * width.count_ones()) as usize {
            return Err(RecordCellError::Rectangle);
        }
        let mut spans = Vec::with_capacity(rects.len());
        for (&rect, piece) in rects.iter().zip(pieces(width, ranks)) {
            if rect.log_columns.checked_add(rect.log_rows) != Some(piece.exponent())
                || !rect.fits_in(MAX_LOG_ROWS)
            {
                return Err(RecordCellError::Rectangle);
            }
            spans.push(RecordSpan {
                rect,
                first: piece.first(),
                log_records: piece.log_records(),
                offset: piece.offset(),
                log_width: piece.log_width(),
            });
        }
        Ok(Self {
            spans,
            ranks,
            width,
        })
    }

    pub fn ranks(&self) -> u64 {
        self.ranks
    }

    pub fn spans(&self) -> &[RecordSpan] {
        &self.spans
    }

    /// `(first, log size)` of each aligned span of the ranks, widest first.
    pub fn rank_spans(&self) -> impl Iterator<Item = (u64, u32)> {
        ranges(self.ranks)
    }

    /// The span holding `record`'s record-local cell `offset`, and the cell's
    /// index in its rectangle.
    pub fn locate(&self, record: u64, offset: u64) -> Result<(&RecordSpan, u64), RecordCellError> {
        if record >= self.ranks || offset >= self.width {
            return Err(RecordCellError::Record { record });
        }
        let position = span_index(self.width, offset) * self.ranks.count_ones()
            + span_index(self.ranks, record);
        let span = self
            .spans
            .get(position as usize)
            .ok_or(RecordCellError::Rectangle)?;
        Ok((
            span,
            ((record - span.first) << span.log_width) + offset - span.offset,
        ))
    }

    /// The cell of `record`'s record-local cell `offset`.
    pub fn cell(&self, record: u64, offset: u64) -> Result<(usize, u64), RecordCellError> {
        let (span, local) = self.locate(record, offset)?;
        Ok(span.rect.cell(local))
    }
}

/// The packed pointer's span rectangles with the record-local offset of each chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedRect {
    rects: RecordRects,
    offsets: Vec<u64>,
}

impl PackedRect {
    /// The cells of one record's nonzero digits, low chunk first. The caller has
    /// checked each digit against its chunk width.
    pub fn digit_cells<'a>(
        &'a self,
        record: u64,
        digits: &'a [u16],
    ) -> Result<impl Iterator<Item = Result<(usize, u64), RecordCellError>> + 'a, RecordCellError>
    {
        if digits.len() != self.offsets.len() {
            return Err(RecordCellError::Chunk {
                chunk: digits.len().min(self.offsets.len()),
            });
        }
        Ok(self
            .offsets
            .iter()
            .zip(digits)
            .filter_map(move |(&offset, &digit)| {
                (digit.checked_sub(1))
                    .map(|index| self.rects.cell(record, offset + u64::from(index)))
            }))
    }
}

#[cfg(test)]
mod tests;
