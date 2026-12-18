//! Dyadic placement of a bigint class's affine pointer indicators.

use crate::bitz::plan::BitzVersion;
use binary_jolt_arith::family::{
    capacity::ranges,
    pointer::{packed::RecordRects, Pointer, PointerError},
    segments::Rect,
};
use binary_jolt_arith::integer::placement::indicator_blocks;
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerBlock {
    first: usize,
    log_width: u32,
    first_rank: u64,
    log_records: u32,
    rect: Rect,
}

impl PointerBlock {
    pub fn columns(&self) -> Range<usize> {
        BigintPointer::block_columns(self.first, self.log_width)
    }

    pub fn rect(&self) -> Rect {
        self.rect
    }

    pub fn records(&self) -> Range<u64> {
        self.first_rank..self.first_rank + (1 << self.log_records)
    }

    pub fn cell(&self, record: usize, indicator: usize) -> Option<(usize, u64)> {
        let rank = record as u64;
        (self.records().contains(&rank) && self.columns().contains(&indicator)).then(|| {
            self.rect.cell(
                ((rank - self.first_rank) << self.log_width) + (indicator - self.first) as u64,
            )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintPointer {
    geometry: Pointer,
    blocks: Vec<PointerBlock>,
    capacity: u64,
    records: Option<RecordRects>,
}

impl BigintPointer {
    pub(crate) fn geometry(log_t: u32) -> Result<Pointer, PointerError> {
        Ok(BitzVersion::XBIGINT
            .bigint_record_layout(log_t)?
            .pointer()
            .clone())
    }

    pub(crate) fn blocks_for(geometry: &Pointer) -> impl Iterator<Item = (usize, u32)> + '_ {
        ranges(geometry.committed_bits() as u64).map(|(first, log)| (first as usize, log))
    }

    pub(crate) fn base_blocks_for(geometry: &Pointer) -> impl Iterator<Item = (usize, u32)> + '_ {
        indicator_blocks(geometry.widths().iter().copied())
    }

    pub(crate) fn block_columns(first: usize, log_width: u32) -> Range<usize> {
        first..first + (1 << log_width)
    }

    #[cfg(test)]
    pub(crate) fn placed(geometry: Pointer, rects: &[Rect]) -> Option<Self> {
        Self::placed_spans(geometry, 1, rects)
    }

    pub(crate) fn placed_spans(geometry: Pointer, capacity: u64, rects: &[Rect]) -> Option<Self> {
        let blocks = Self::place_blocks(Self::blocks_for(&geometry), capacity, rects)?;
        let records = Some(geometry.pointer_rects(rects, capacity).ok()?);
        Some(Self {
            geometry,
            blocks,
            capacity,
            records,
        })
    }

    pub(crate) fn placed_base(geometry: Pointer, capacity: u64, rects: &[Rect]) -> Option<Self> {
        let blocks = Self::place_blocks(Self::base_blocks_for(&geometry), capacity, rects)?;
        Some(Self {
            geometry,
            blocks,
            capacity,
            records: None,
        })
    }

    fn place_blocks(
        columns: impl Iterator<Item = (usize, u32)>,
        capacity: u64,
        rects: &[Rect],
    ) -> Option<Vec<PointerBlock>> {
        if capacity == 0 {
            return None;
        }
        let mut blocks = Vec::with_capacity(rects.len());
        let mut rects = rects.iter();
        for (first, log_width) in columns {
            for (first_rank, log_records) in ranges(capacity) {
                let rect = *rects.next()?;
                if rect.log_rows.checked_add(rect.log_columns)? != log_width + log_records {
                    return None;
                }
                blocks.push(PointerBlock {
                    first,
                    log_width,
                    first_rank,
                    log_records,
                    rect,
                });
            }
        }
        rects.next().is_none().then_some(blocks)
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }
    pub fn record_rects(&self) -> Option<&RecordRects> {
        self.records.as_ref()
    }

    pub fn pointer(&self) -> &Pointer {
        &self.geometry
    }

    pub fn blocks(&self) -> &[PointerBlock] {
        &self.blocks
    }
}
