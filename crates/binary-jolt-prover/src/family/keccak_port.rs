#[cfg(test)]
use crate::family::scatter::execute_band_jobs;
use crate::family::scatter::{band_record_range, live_row_count, BandJob};
use binary_jolt_arith::family::capacity;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::stages::link::keccak_port::{
    KeccakPortError, KeccakPortRecord, KeccakPortShape, KeccakSegment,
};
use binary_jolt_verifier::stages::reduce::ports::PointerSegments;
use rayon::prelude::*;
use std::sync::Arc;
use thiserror::Error;

const PAR_RECORDS_THRESHOLD: usize = 2048;

#[derive(Debug, Error)]
pub(super) enum WriteError {
    #[error("{actual} records where the shape has {expected}")]
    Records { expected: u64, actual: usize },
    #[error("{actual} rectangles for {expected} allocator entries")]
    RectCount { expected: usize, actual: usize },
    #[error(transparent)]
    Cell(#[from] KeccakPortError),
}

#[derive(Clone, Copy)]
struct PointerRun {
    shift: u32,
    mask: usize,
    digit_lo: usize,
    digit_len: usize,
    bit_base: usize,
}

/// Sets the records' cells at their placed rectangles, preserving the other cells.
#[cfg(test)]
pub(super) fn write_rows(
    shape: &KeccakPortShape,
    rects: &[Rect],
    records: &[KeccakPortRecord],
    rows: &mut [BitsRow],
) -> Result<(), WriteError> {
    let mut jobs = Vec::new();
    collect_jobs(rows.len(), shape, rects, records, &mut jobs)?;
    execute_band_jobs(rows, &jobs)
        .map_err(|_| WriteError::Cell(KeccakPortError::Cell { record: 0 }))
}

/// Validates Keccak port records and appends row-band scatter jobs for every segment.
pub(super) fn collect_jobs<'a>(
    total_rows: usize,
    shape: &'a KeccakPortShape,
    rects: &[Rect],
    records: &'a [KeccakPortRecord],
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), WriteError> {
    let expected = shape.capacity();
    if records.len() as u64 != expected {
        return Err(WriteError::Records {
            expected,
            actual: records.len(),
        });
    }
    let segments = shape.exponents().len();
    if rects.len() != segments {
        return Err(WriteError::RectCount {
            expected: segments,
            actual: rects.len(),
        });
    }
    validate_records(shape, records)?;

    let dead = shape.dead();
    let live_count = records
        .iter()
        .rposition(|r| r != dead)
        .map_or(0, |last| last + 1);
    let rank_spans: Vec<(u64, u32)> = capacity::ranges(expected).collect();
    for segment in shape.segments() {
        match segment {
            KeccakSegment::S12 => {
                collect_word_jobs(
                    total_rows,
                    shape,
                    segment,
                    &rank_spans,
                    rects,
                    records,
                    records.len(),
                    |r| r.s12.as_slice(),
                    jobs,
                )?;
            }
            KeccakSegment::Increment => {
                collect_word_jobs(
                    total_rows,
                    shape,
                    segment,
                    &rank_spans,
                    rects,
                    records,
                    live_count,
                    |r| r.increment.as_slice(),
                    jobs,
                )?;
            }
            KeccakSegment::Flags => {
                let col_seg = shape
                    .first_segment(segment)
                    .ok_or(KeccakPortError::Cell { record: 0 })?;
                for (rank_span, &(rec_start, rec_log)) in rank_spans.iter().enumerate() {
                    let rect = *rects
                        .get(shape.rect_index(col_seg, rank_span))
                        .ok_or(KeccakPortError::Cell { record: rec_start })?;
                    let slice = live_record_slice(records, rec_start, rec_log, live_count)?;
                    push_rect_job(
                        total_rows,
                        rect,
                        1,
                        rec_start,
                        slice,
                        move |row_strip, rec_strip| {
                            write_flags_strip(row_strip, rec_strip, rect);
                        },
                        jobs,
                    )?;
                }
            }
            KeccakSegment::Cycle => {
                collect_pointer_jobs(
                    total_rows,
                    shape,
                    segment,
                    &rank_spans,
                    rects,
                    records,
                    live_count,
                    |r| r.cycle,
                    jobs,
                )?;
            }
            KeccakSegment::Base(port) => {
                collect_pointer_jobs(
                    total_rows,
                    shape,
                    segment,
                    &rank_spans,
                    rects,
                    records,
                    live_count,
                    move |r| r.bases[port],
                    jobs,
                )?;
            }
        }
    }
    Ok(())
}

fn validate_records(
    shape: &KeccakPortShape,
    records: &[KeccakPortRecord],
) -> Result<(), WriteError> {
    if records.len() < PAR_RECORDS_THRESHOLD {
        for (record, data) in records.iter().enumerate() {
            shape.validate_record(record as u64, data)?;
        }
    } else if let Some(err) = records
        .par_iter()
        .enumerate()
        .find_map_first(|(record, data)| shape.validate_record(record as u64, data).err())
    {
        return Err(err.into());
    }
    Ok(())
}

fn record_slice(
    records: &[KeccakPortRecord],
    rec_start: u64,
    rec_log: u32,
) -> Result<&[KeccakPortRecord], WriteError> {
    let err = || WriteError::Cell(KeccakPortError::Cell { record: rec_start });
    let start = usize::try_from(rec_start).map_err(|_| err())?;
    let count = 1usize.checked_shl(rec_log).ok_or_else(err)?;
    let end = start.checked_add(count).ok_or_else(err)?;
    records.get(start..end).ok_or_else(err)
}

fn live_record_slice(
    records: &[KeccakPortRecord],
    rec_start: u64,
    rec_log: u32,
    live_limit: usize,
) -> Result<&[KeccakPortRecord], WriteError> {
    let slice = record_slice(records, rec_start, rec_log)?;
    let start = usize::try_from(rec_start)
        .map_err(|_| WriteError::Cell(KeccakPortError::Cell { record: rec_start }))?;
    let live = live_limit.saturating_sub(start).min(slice.len());
    Ok(&slice[..live])
}

#[expect(
    clippy::too_many_arguments,
    reason = "segment geometry, record spans, accessor and output job list"
)]
fn collect_word_jobs<'a>(
    total_rows: usize,
    shape: &KeccakPortShape,
    segment: KeccakSegment,
    rank_spans: &[(u64, u32)],
    rects: &[Rect],
    records: &'a [KeccakPortRecord],
    live_limit: usize,
    words: fn(&KeccakPortRecord) -> &[u64],
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), WriteError> {
    for piece in shape.word_segments(segment) {
        let log_width = u64::BITS.ilog2() + piece.lane_bits as u32;
        let lanes = 1usize << piece.lane_bits;
        let first_lane = piece.first_lane;
        for (rank_span, &(rec_start, rec_log)) in rank_spans.iter().enumerate() {
            let rect = *rects
                .get(shape.rect_index(piece.segment, rank_span))
                .ok_or(KeccakPortError::Cell { record: rec_start })?;
            let slice = live_record_slice(records, rec_start, rec_log, live_limit)?;
            push_rect_job(
                total_rows,
                rect,
                log_width,
                rec_start,
                slice,
                move |row_strip, rec_strip| {
                    write_word_strip(row_strip, rec_strip, rect, first_lane, lanes, words);
                },
                jobs,
            )?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "segment geometry, record spans, pointer accessor and output job list"
)]
fn collect_pointer_jobs<'a>(
    total_rows: usize,
    shape: &KeccakPortShape,
    segment: KeccakSegment,
    rank_spans: &[(u64, u32)],
    rects: &[Rect],
    records: &'a [KeccakPortRecord],
    live_limit: usize,
    value: impl Fn(&KeccakPortRecord) -> usize + Copy + Send + Sync + 'a,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), WriteError> {
    let pointer = shape
        .pointer_segments(segment)
        .ok_or(KeccakPortError::Cell { record: 0 })?;
    let widths = shape
        .pointer_widths(segment)
        .ok_or(KeccakPortError::Cell { record: 0 })?;
    for block in &pointer.blocks {
        let runs = Arc::new(pointer_runs(
            widths,
            &pointer,
            block.columns.start,
            block.columns.end,
        ));
        let log_width = block.columns.len().ilog2();
        for (rank_span, &(rec_start, rec_log)) in rank_spans.iter().enumerate() {
            let rect = *rects
                .get(shape.rect_index(block.segment, rank_span))
                .ok_or(KeccakPortError::Cell { record: rec_start })?;
            let slice = live_record_slice(records, rec_start, rec_log, live_limit)?;
            let runs = Arc::clone(&runs);
            push_rect_job(
                total_rows,
                rect,
                log_width,
                rec_start,
                slice,
                move |row_strip, rec_strip| {
                    write_pointer_strip(row_strip, rec_strip, rect, log_width, &runs, value);
                },
                jobs,
            )?;
        }
    }
    Ok(())
}

fn pointer_runs(
    widths: &[u32],
    pointer: &PointerSegments,
    span_start: usize,
    span_end: usize,
) -> Vec<PointerRun> {
    let mut shift = 0u32;
    let mut runs = Vec::new();
    for (&width, chunk) in widths.iter().zip(&pointer.chunks) {
        let mask = (1usize << width) - 1;
        let first = span_start.max(chunk.start);
        let end = span_end.min(chunk.end);
        if first < end {
            runs.push(PointerRun {
                shift,
                mask,
                digit_lo: first - chunk.start + 1,
                digit_len: end - first,
                bit_base: first - span_start,
            });
        }
        shift += width;
    }
    runs
}

fn push_rect_job<'a>(
    total_rows: usize,
    rect: Rect,
    log_width: u32,
    rec_start: u64,
    records: &'a [KeccakPortRecord],
    write_strip: impl Fn(&mut [BitsRow], &[KeccakPortRecord]) + Send + Sync + 'a,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), WriteError> {
    let err = || WriteError::Cell(KeccakPortError::Cell { record: rec_start });
    let needed_rows = live_row_count(rect.log_columns, log_width, records.len()).ok_or_else(err)?;
    let rows_per_record = 1usize
        .checked_shl(log_width.saturating_sub(rect.log_columns))
        .ok_or_else(err)?;
    let job = BandJob::new_live(
        total_rows,
        rect,
        rows_per_record,
        needed_rows,
        move |row_strip, first_row| {
            let range = band_record_range(
                rect.log_columns,
                log_width,
                first_row,
                row_strip.len(),
                records.len(),
            );
            if !range.is_empty() {
                write_strip(row_strip, &records[range]);
            }
            Ok(())
        },
    )
    .ok_or_else(err)?;
    jobs.push(job);
    Ok(())
}

#[inline(always)]
fn or_bits(row: &mut BitsRow, col: usize, bits: u64) {
    if bits == 0 {
        return;
    }
    let word = col / 64;
    let shift = col % 64;
    row[word] |= bits << shift;
    if shift != 0 && word + 1 < row.len() {
        let hi = bits >> (64 - shift);
        if hi != 0 {
            row[word + 1] |= hi;
        }
    }
}

fn write_word_strip(
    row_strip: &mut [BitsRow],
    rec_strip: &[KeccakPortRecord],
    rect: Rect,
    first_lane: usize,
    lanes: usize,
    words: impl Fn(&KeccakPortRecord) -> &[u64],
) {
    if rect.log_columns >= 6 && rect.column.is_multiple_of(64) {
        let word_col = rect.column / 64;
        let words_per_row = 1usize << (rect.log_columns - 6);
        if lanes >= words_per_row {
            let rows_per_rec = lanes / words_per_row;
            if words_per_row == 4 {
                for (rec_rows, rec) in row_strip.chunks_exact_mut(rows_per_rec).zip(rec_strip) {
                    let src = &words(rec)[first_lane..first_lane + lanes];
                    for (row, src_row) in rec_rows.iter_mut().zip(src.as_chunks::<4>().0) {
                        if (src_row[0] | src_row[1] | src_row[2] | src_row[3]) == 0 {
                            continue;
                        }
                        row[0] |= src_row[0];
                        row[1] |= src_row[1];
                        row[2] |= src_row[2];
                        row[3] |= src_row[3];
                    }
                }
            } else {
                for (rec_rows, rec) in row_strip.chunks_exact_mut(rows_per_rec).zip(rec_strip) {
                    let src = &words(rec)[first_lane..first_lane + lanes];
                    for (row, src_row) in rec_rows.iter_mut().zip(src.chunks_exact(words_per_row)) {
                        for (dst, &val) in row[word_col..word_col + words_per_row]
                            .iter_mut()
                            .zip(src_row)
                        {
                            if val != 0 {
                                *dst |= val;
                            }
                        }
                    }
                }
            }
        } else {
            let recs_per_row = words_per_row / lanes;
            for (row, chunk) in row_strip.iter_mut().zip(rec_strip.chunks(recs_per_row)) {
                for (slot, rec) in chunk.iter().enumerate() {
                    let src = &words(rec)[first_lane..first_lane + lanes];
                    let start = word_col + slot * lanes;
                    for (dst, &val) in row[start..start + lanes].iter_mut().zip(src) {
                        if val != 0 {
                            *dst |= val;
                        }
                    }
                }
            }
        }
        return;
    }

    if rect.log_columns < 6 {
        let cols = 1u32 << rect.log_columns;
        let mask = (1u64 << cols) - 1;
        let rows_per_lane = (u64::BITS / cols) as usize;
        let rows_per_rec = lanes * rows_per_lane;
        for (rec_rows, rec) in row_strip.chunks_exact_mut(rows_per_rec).zip(rec_strip) {
            let src = &words(rec)[first_lane..first_lane + lanes];
            for (lane_rows, &word) in rec_rows.chunks_exact_mut(rows_per_lane).zip(src) {
                if word == 0 {
                    continue;
                }
                let mut rest = word;
                for row in lane_rows {
                    or_bits(row, rect.column, rest & mask);
                    rest >>= cols;
                }
            }
        }
        return;
    }

    let words_per_row = 1usize << (rect.log_columns - 6);
    if lanes >= words_per_row {
        let rows_per_rec = lanes / words_per_row;
        for (rec_rows, rec) in row_strip.chunks_exact_mut(rows_per_rec).zip(rec_strip) {
            let src = &words(rec)[first_lane..first_lane + lanes];
            for (row, src_row) in rec_rows.iter_mut().zip(src.chunks_exact(words_per_row)) {
                for (k, &val) in src_row.iter().enumerate() {
                    or_bits(row, rect.column + 64 * k, val);
                }
            }
        }
    } else {
        let recs_per_row = words_per_row / lanes;
        for (row, chunk) in row_strip.iter_mut().zip(rec_strip.chunks(recs_per_row)) {
            for (slot, rec) in chunk.iter().enumerate() {
                let src = &words(rec)[first_lane..first_lane + lanes];
                for (k, &val) in src.iter().enumerate() {
                    or_bits(row, rect.column + 64 * (slot * lanes + k), val);
                }
            }
        }
    }
}

fn write_flags_strip(row_strip: &mut [BitsRow], rec_strip: &[KeccakPortRecord], rect: Rect) {
    if rect.log_columns == 0 {
        for (rec_rows, rec) in row_strip.as_chunks_mut::<2>().0.iter_mut().zip(rec_strip) {
            if rec.flags[0] {
                or_bits(&mut rec_rows[0], rect.column, 1);
            }
            if rec.flags[1] {
                or_bits(&mut rec_rows[1], rect.column, 1);
            }
        }
        return;
    }
    let recs_per_row = 1usize << (rect.log_columns - 1);
    if rect.log_columns >= 6 && rect.column.is_multiple_of(64) {
        let word_col = rect.column / 64;
        for (row, chunk) in row_strip.iter_mut().zip(rec_strip.chunks(recs_per_row)) {
            for (word_idx, word_recs) in chunk.chunks(32).enumerate() {
                let mut acc = 0u64;
                for (k, rec) in word_recs.iter().enumerate() {
                    let bits = u64::from(rec.flags[0]) | (u64::from(rec.flags[1]) << 1);
                    acc |= bits << (2 * k);
                }
                if acc != 0 {
                    row[word_col + word_idx] |= acc;
                }
            }
        }
    } else {
        for (row, chunk) in row_strip.iter_mut().zip(rec_strip.chunks(recs_per_row)) {
            for (word_idx, word_recs) in chunk.chunks(32).enumerate() {
                let mut acc = 0u64;
                for (k, rec) in word_recs.iter().enumerate() {
                    let bits = u64::from(rec.flags[0]) | (u64::from(rec.flags[1]) << 1);
                    acc |= bits << (2 * k);
                }
                or_bits(row, rect.column + 64 * word_idx, acc);
            }
        }
    }
}

fn write_pointer_strip(
    row_strip: &mut [BitsRow],
    rec_strip: &[KeccakPortRecord],
    rect: Rect,
    log_width: u32,
    runs: &[PointerRun],
    value: impl Fn(&KeccakPortRecord) -> usize,
) {
    if log_width <= 6 && rect.log_columns >= 6 && rect.column.is_multiple_of(64) {
        let word_col = rect.column / 64;
        let words_per_row = 1usize << (rect.log_columns - 6);
        let recs_per_word = 1usize << (6 - log_width);
        let recs_per_row = words_per_row * recs_per_word;
        for (row, row_recs) in row_strip.iter_mut().zip(rec_strip.chunks(recs_per_row)) {
            for (word_idx, word_recs) in row_recs.chunks(recs_per_word).enumerate() {
                let mut acc = 0u64;
                for (k, rec) in word_recs.iter().enumerate() {
                    let ptr = value(rec);
                    if ptr == 0 {
                        continue;
                    }
                    let base = k << log_width;
                    for run in runs {
                        let delta = ((ptr >> run.shift) & run.mask).wrapping_sub(run.digit_lo);
                        if delta < run.digit_len {
                            acc |= 1u64 << (base + run.bit_base + delta);
                        }
                    }
                }
                if acc != 0 {
                    row[word_col + word_idx] |= acc;
                }
            }
        }
        return;
    }

    let col_mask = (1u64 << rect.log_columns) - 1;
    for (k, rec) in rec_strip.iter().enumerate() {
        let ptr = value(rec);
        if ptr == 0 {
            continue;
        }
        let rec_base = (k as u64) << log_width;
        for run in runs {
            let delta = ((ptr >> run.shift) & run.mask).wrapping_sub(run.digit_lo);
            if delta < run.digit_len {
                let x = rec_base + (run.bit_base + delta) as u64;
                let col = rect.column + (x & col_mask) as usize;
                let row_idx = (x >> rect.log_columns) as usize;
                row_strip[row_idx][col / 64] |= 1u64 << (col % 64);
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "differential tests use valid constructed shapes and placements"
)]
mod tests {
    use super::*;
    use binary_jolt_arith::family::segments::Site;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::{Addon, Configuration, Layout, SHEET_COLUMNS};
    use std::num::NonZeroU32;

    fn reference_write_rows(
        shape: &KeccakPortShape,
        rects: &[Rect],
        records: &[KeccakPortRecord],
        rows: &mut [BitsRow],
    ) -> Result<(), WriteError> {
        for (record, data) in (0_u64..).zip(records) {
            shape.visit_cells(record, data, |(segment, local)| {
                let (column, row) = rects
                    .get(segment)
                    .ok_or(KeccakPortError::Cell { record })?
                    .cell(local);
                let word = usize::try_from(row)
                    .ok()
                    .and_then(|row| rows.get_mut(row))
                    .and_then(|row| row.get_mut(column / 64))
                    .ok_or(KeccakPortError::Cell { record })?;
                *word |= 1 << (column % 64);
                Ok(())
            })?;
        }
        Ok(())
    }

    fn synth_records(shape: &KeccakPortShape, count: usize) -> Vec<KeccakPortRecord> {
        let ports = shape.partition().ports().count();
        let written = shape.partition().writer().map_or(0, |(_, abi)| abi.words);
        let cycle_mask = (1usize << shape.cycle_layout().bits()) - 1;
        let base_mask = (1usize << shape.base_layout().bits()) - 1;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        (0..count)
            .map(|i| {
                if i % 7 == 0 {
                    return shape.dead().clone();
                }
                let mut s12 = [0; 32];
                for word in &mut s12[..25] {
                    *word = next();
                }
                let mut increment = [0; 25];
                for word in &mut increment[..written] {
                    *word = next();
                }
                let mut bases = [0; 3];
                for base in &mut bases[..ports] {
                    *base = (next() as usize) & base_mask;
                }
                KeccakPortRecord {
                    s12,
                    flags: [i % 2 == 1, i % 3 == 0],
                    cycle: (next() as usize) & cycle_mask,
                    bases,
                    increment,
                }
            })
            .collect()
    }

    fn assert_matches_reference(
        shape: &KeccakPortShape,
        rects: &[Rect],
        records: &[KeccakPortRecord],
        row_count: usize,
    ) {
        let background = [
            0x0102_0304_0506_0708_u64,
            0x1112_1314_1516_1718,
            0x2122_2324_2526_2728,
            0x3132_3334_3536_3738,
        ];
        let mut fast = vec![background; row_count];
        let mut reference = vec![background; row_count];
        write_rows(shape, rects, records, &mut fast).unwrap();
        reference_write_rows(shape, rects, records, &mut reference).unwrap();
        assert_eq!(fast, reference);
    }

    // keep: (c) parallel word-write matches bit-by-bit visit_cells across wide/narrow rects, partial spans, log_T = 31, and unaligned columns
    #[test]
    fn write_rows_matches_bit_reference_across_geometries() {
        let cfg = Configuration::RV64I.with(Addon::Xkeccak);
        let layout = Layout::new_with_configuration(8, 20, 0x8000_0000, cfg).unwrap();
        for (partition, capacity, log_t) in [
            (KeccakPartition::Sponge, 13, 18),
            (KeccakPartition::Short, 28, 18),
            (KeccakPartition::Sponge, 5000, 18),
            (KeccakPartition::Short, 2500, 18),
        ] {
            let shape = KeccakPortShape::with_capacity(
                partition,
                NonZeroU32::new(capacity).unwrap(),
                log_t,
                &layout,
            )
            .unwrap();
            let placement = Site::new(&layout, log_t)
                .unwrap()
                .place(&shape.exponents())
                .unwrap();
            let row_count = (1usize << log_t) << placement.log_committed_sheets();
            let records = synth_records(&shape, capacity as usize);
            assert_matches_reference(&shape, placement.rects(), &records, row_count);
        }

        // Exercise narrow (log_columns 0..=7), log_width = 7 (log_T = 31), and unaligned columns.
        let shape = KeccakPortShape::with_capacity(
            KeccakPartition::Short,
            NonZeroU32::new(13).unwrap(),
            31,
            &layout,
        )
        .unwrap();
        let exponents = shape.exponents();
        let records = synth_records(&shape, 13);
        let mut rects = Vec::with_capacity(exponents.len());
        let mut next_row = 0u64;
        for (i, &exp) in exponents.iter().enumerate() {
            let log_columns = (i as u32 % 9).min(exp);
            let log_rows = exp - log_columns;
            let cols = 1usize << log_columns;
            let column = if i % 3 == 0 && cols <= 192 {
                // Deliberately unaligned column crossing a 64-bit boundary when cols >= 8.
                61.min(SHEET_COLUMNS - cols)
            } else {
                0
            };
            rects.push(Rect {
                column,
                row: next_row,
                log_columns,
                log_rows,
            });
            next_row += 1u64 << log_rows;
        }
        assert_matches_reference(&shape, &rects, &records, next_row as usize);
    }

    // keep: (e) invalid records and mismatched counts/bounds are rejected with the same error variants
    #[test]
    fn write_rows_rejects_invalid_records_and_bounds() {
        let cfg = Configuration::RV64I.with(Addon::Xkeccak);
        let layout = Layout::new_with_configuration(8, 20, 0x8000_0000, cfg).unwrap();
        let shape = KeccakPortShape::with_capacity(
            KeccakPartition::Sponge,
            NonZeroU32::new(3).unwrap(),
            14,
            &layout,
        )
        .unwrap();
        let placement = Site::new(&layout, 14)
            .unwrap()
            .place(&shape.exponents())
            .unwrap();
        let mut rows = vec![[0; 4]; (1usize << 14) << placement.log_committed_sheets()];
        let valid = synth_records(&shape, 3);

        assert!(matches!(
            write_rows(&shape, placement.rects(), &valid[..2], &mut rows),
            Err(WriteError::Records {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            write_rows(&shape, &placement.rects()[..1], &valid, &mut rows),
            Err(WriteError::RectCount { actual: 1, .. })
        ));

        let mut bad_s12 = valid.clone();
        bad_s12[2].s12[25] = 1;
        assert!(matches!(
            write_rows(&shape, placement.rects(), &bad_s12, &mut rows),
            Err(WriteError::Cell(KeccakPortError::Cell { record: 2 }))
        ));

        let mut bad_cycle = valid.clone();
        bad_cycle[1].cycle = 1 << shape.cycle_layout().bits();
        assert!(matches!(
            write_rows(&shape, placement.rects(), &bad_cycle, &mut rows),
            Err(WriteError::Cell(KeccakPortError::Cycle { .. }))
        ));

        let mut bad_base = valid.clone();
        bad_base[0].bases[2] = 1;
        assert!(matches!(
            write_rows(&shape, placement.rects(), &bad_base, &mut rows),
            Err(WriteError::Cell(KeccakPortError::Cell { record: 0 }))
        ));

        let mut bad_base_range = valid.clone();
        bad_base_range[0].bases[2] = 1 << shape.base_layout().bits();
        assert!(matches!(
            write_rows(&shape, placement.rects(), &bad_base_range, &mut rows),
            Err(WriteError::Cell(KeccakPortError::Base { port: 2 }))
        ));
    }
}
