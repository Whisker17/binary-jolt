//! The record batch for binary-field instruction families.

pub mod gf;

use super::RecordPrepareError;
use crate::family::{
    failure,
    scatter::{band_record_range, live_row_count, BandJob},
};
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::stages::link::binary::{BinaryRecordShape, STAGE};
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::VerifierError;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use std::sync::Arc;

fn invalid(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
}

fn error(reason: impl ToString) -> RecordPrepareError {
    invalid(reason).into()
}

/// Call-major packed cells. Arbitrary committed bits, including malformed
/// pointers and padding, remain writable through [`BinaryRecordGroup::set`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryRecordTable {
    pub groups: Vec<BinaryRecordGroup>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryRecordGroup {
    width: usize,
    rows: usize,
    bits: Vec<u64>,
}

impl BinaryRecordGroup {
    fn new(width: usize, rows: usize) -> Result<Self, VerifierError> {
        let cells = width
            .checked_mul(rows)
            .ok_or_else(|| invalid("binary table size"))?;
        Ok(Self {
            width,
            rows,
            bits: vec![0; cells.div_ceil(64)],
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    fn index(&self, record: usize, column: usize) -> Result<usize, VerifierError> {
        if record >= self.rows || column >= self.width {
            return Err(invalid("binary cell outside group"));
        }
        Ok(record * self.width + column)
    }

    pub fn bit(&self, record: usize, column: usize) -> Result<bool, VerifierError> {
        let bit = self.index(record, column)?;
        Ok(self.bits[bit / 64] >> (bit % 64) & 1 != 0)
    }

    pub fn set(&mut self, record: usize, column: usize, value: bool) -> Result<(), VerifierError> {
        let bit = self.index(record, column)?;
        let mask = 1 << (bit % 64);
        if value {
            self.bits[bit / 64] |= mask;
        } else {
            self.bits[bit / 64] &= !mask;
        }
        Ok(())
    }

    fn packed_word(&self, record: usize, column: usize, count: usize) -> u64 {
        let bit = record * self.width + column;
        let limb = bit / 64;
        let offset = bit % 64;
        let low = self.bits[limb] >> offset;
        if offset + count > 64 {
            low | (self.bits[limb + 1] << (64 - offset))
        } else {
            low
        }
    }
}

#[derive(Clone, Copy)]
struct TileRun<'a> {
    source: Option<(&'a BinaryRecordGroup, usize)>,
    count: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "binary physical tile scatter shares precomputed source runs across row bands"
)]
fn write_binary_range(
    slice: &mut [BitsRow],
    local_rect: Rect,
    rect_width: usize,
    first: usize,
    rank_start: usize,
    rank_count: usize,
    width: usize,
    runs: &[TileRun<'_>],
    already_clear: bool,
) -> Result<(), RecordPrepareError> {
    for rel in 0..rank_count {
        let call = first + rank_start + rel;
        let mut local = rel * width;
        for &TileRun { source, count } in runs {
            let mut value =
                source.map_or(0, |(group, column)| group.packed_word(call, column, count));
            if already_clear && (value & (u64::MAX >> (64 - count))) == 0 {
                local += count;
                continue;
            }
            let mut remaining = count;
            while remaining != 0 {
                let (column, row) = local_rect.cell(local as u64);
                let shift = column % 64;
                let row_remaining = rect_width - (local & (rect_width - 1));
                let take = remaining.min(64 - shift).min(row_remaining);
                let mask = u64::MAX >> (64 - take);
                let bits = value & mask;
                if !already_clear || bits != 0 {
                    let limb = slice
                        .get_mut(row as usize)
                        .and_then(|row| row.get_mut(column / 64))
                        .ok_or_else(|| error("binary physical cell outside commitment"))?;
                    if already_clear {
                        *limb |= bits << shift;
                    } else {
                        *limb = (*limb & !(mask << shift)) | (bits << shift);
                    }
                }
                value = if take == 64 { 0 } else { value >> take };
                remaining -= take;
                local += take;
            }
        }
    }
    Ok(())
}

impl BinaryRecordTable {
    fn tile_runs<'a>(
        &'a self,
        shape: &BinaryRecordShape,
        tile: usize,
        width: usize,
    ) -> Result<Vec<TileRun<'a>>, RecordPrepareError> {
        let mut runs = Vec::new();
        let mut offset = 0;
        while offset < width {
            let source = shape.physical_source(tile, offset);
            let count = 1
                + (1..(width - offset).min(64))
                    .take_while(|&delta| {
                        shape.physical_source(tile, offset + delta)
                            == source.map(|(group, column)| (group, column + delta))
                    })
                    .count();
            let source = source
                .map(|(group, column)| {
                    self.groups
                        .get(group)
                        .filter(|group| column + count <= group.width())
                        .map(|group| (group, column))
                        .ok_or_else(|| error("binary physical source outside record"))
                })
                .transpose()?;
            runs.push(TileRun { source, count });
            offset += count;
        }
        Ok(runs)
    }

    /// Collects validated row-band scatter jobs for every power-of-two tile.
    /// Returns `Ok(false)` without appending jobs if any tile width is non-dyadic.
    pub(crate) fn collect_jobs<'a>(
        &'a self,
        total_rows: usize,
        shape: &BinaryRecordShape,
        rects: &[Rect],
        already_clear: bool,
        jobs: &mut Vec<BandJob<'a>>,
    ) -> Result<bool, RecordPrepareError> {
        let _span = tracing::info_span!("mext.binary.write", family = shape.kind()).entered();
        self.check(shape)?;
        let capacity = shape.physical_capacity(rects)?;
        let widths = shape.physical_group_widths();
        if widths
            .iter()
            .any(|&width| width == 0 || !width.is_power_of_two())
        {
            return Ok(false);
        }
        let groups = rects.chunks_exact(capacity.count_ones() as usize);
        for (tile, (spans, width)) in groups.zip(widths).enumerate() {
            let runs = Arc::new(self.tile_runs(shape, tile, width)?);
            let log_width = width.ilog2();
            for (rect, (first, log)) in spans.iter().zip(ranges(capacity)) {
                if rect.log_columns.checked_add(rect.log_rows) != Some(log_width + log) {
                    return Err(error("binary physical segment dimensions"));
                }
                let rect_width = 1_usize << rect.log_columns;
                let total_ranks = 1_usize << log;
                let rows_per_record = 1_usize << log_width.saturating_sub(rect.log_columns);
                let live_rows = live_row_count(rect.log_columns, log_width, total_ranks)
                    .ok_or_else(|| error("binary physical segment dimensions"))?;
                let local_rect = Rect { row: 0, ..*rect };
                let runs = Arc::clone(&runs);
                let first_call = first as usize;
                let job = BandJob::new_live(
                    total_rows,
                    *rect,
                    rows_per_record,
                    live_rows,
                    move |slice, first_row| {
                        let range = band_record_range(
                            local_rect.log_columns,
                            log_width,
                            first_row,
                            slice.len(),
                            total_ranks,
                        );
                        if range.is_empty() {
                            return Ok(());
                        }
                        write_binary_range(
                            slice,
                            local_rect,
                            rect_width,
                            first_call,
                            range.start,
                            range.len(),
                            width,
                            &runs,
                            already_clear,
                        )
                        .map_err(failure)
                    },
                )
                .ok_or_else(|| error("binary physical cell outside commitment"))?;
                jobs.push(job);
            }
        }
        Ok(true)
    }

    /// Commit through the descriptor's map, shared with its tensor compiler.
    pub fn write(
        &self,
        rows: &mut [BitsRow],
        shape: &BinaryRecordShape,
        rects: &[Rect],
    ) -> Result<(), RecordPrepareError> {
        let _span = tracing::info_span!("mext.binary.write", family = shape.kind()).entered();
        // Packed reads assume every source group contains the full record domain.
        self.check(shape)?;
        let capacity = shape.physical_capacity(rects)?;
        let groups = rects.chunks_exact(capacity.count_ones() as usize);
        for (tile, (spans, width)) in groups.zip(shape.physical_group_widths()).enumerate() {
            // Consecutive source bits and pointer holes can share one masked
            // commit-table write. Resolve the descriptor mapping once per tile.
            let runs = self.tile_runs(shape, tile, width)?;
            for (rect, (first, log)) in spans.iter().zip(ranges(capacity)) {
                if rect.log_columns.checked_add(rect.log_rows) != Some(width.ilog2() + log) {
                    return Err(error("binary physical segment dimensions"));
                }
                let rect_width = 1usize << rect.log_columns;
                let total_ranks = 1usize << log;
                let write_range = |rank_start: usize,
                                   rank_count: usize,
                                   slice: &mut [BitsRow],
                                   local_rect: Rect|
                 -> Result<(), RecordPrepareError> {
                    write_binary_range(
                        slice,
                        local_rect,
                        rect_width,
                        first as usize,
                        rank_start,
                        rank_count,
                        width,
                        &runs,
                        false,
                    )
                };
                const BIN_WRITE_CHUNK: usize = 256;
                let start_row = usize::try_from(rect.row)
                    .map_err(|_| error("binary physical cell outside commitment"))?;
                let rect_rows_count = 1usize << rect.log_rows;
                let end_row = start_row
                    .checked_add(rect_rows_count)
                    .ok_or_else(|| error("binary physical cell outside commitment"))?;
                let rect_slice = rows
                    .get_mut(start_row..end_row)
                    .ok_or_else(|| error("binary physical cell outside commitment"))?;
                let local_rect = Rect { row: 0, ..*rect };
                let rows_per_chunk = if rect.log_columns <= 8 {
                    (BIN_WRITE_CHUNK * width) >> rect.log_columns
                } else {
                    0
                };
                if total_ranks <= BIN_WRITE_CHUNK || rows_per_chunk == 0 {
                    write_range(0, total_ranks, rect_slice, local_rect)?;
                } else {
                    rect_slice
                        .par_chunks_mut(rows_per_chunk)
                        .enumerate()
                        .try_for_each(|(chunk_idx, slice)| {
                            let rank_start = chunk_idx * BIN_WRITE_CHUNK;
                            let rank_count = BIN_WRITE_CHUNK.min(total_ranks - rank_start);
                            write_range(rank_start, rank_count, slice, local_rect)
                        })?;
                }
            }
        }
        Ok(())
    }

    pub fn check(&self, shape: &BinaryRecordShape) -> Result<(), RecordPrepareError> {
        let widths = shape.group_widths();
        if widths.len() != self.groups.len() {
            return Err(error("binary table group count"));
        }
        let record_count = 1_usize << shape.records();
        for (group, width) in self.groups.iter().zip(widths) {
            if group.len() != record_count || group.width() != width {
                return Err(error("binary table dimensions"));
            }
        }
        Ok(())
    }
}

fn scoped_round(
    polynomial: &UnivariatePoly<F128>,
    degree: usize,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    let width = degree + 1;
    if polynomial
        .coefficients()
        .iter()
        .skip(width)
        .any(|&v| v != F128::zero())
    {
        return Err(SumcheckError::backend(error(
            "binary member exceeds its variable scope",
        )));
    }
    let mut coefficients =
        polynomial.coefficients()[..polynomial.coefficients().len().min(width)].to_vec();
    while coefficients.len() > 2 && coefficients.last() == Some(&F128::zero()) {
        let _ = coefficients.pop();
    }
    Ok(UnivariatePoly::new(coefficients))
}

#[cfg(test)]
mod adversarial;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "admitted binary fixtures"
)]
mod gf_tests;
