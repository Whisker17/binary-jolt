//! Writes grouped advice and packed pointer indicators into the unified M rectangles.

pub(crate) mod input;

use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::family::pointer::PointerError;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::BitsRow;
use rayon::prelude::*;
#[cfg(test)]
use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

use super::witness::GroupedBlock;
use crate::family::{
    failure,
    scatter::{live_row_count, BandJob},
};
use crate::integer::IntegerRecords;

/// A grouped witness that cannot be written under its public placement.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WriteError {
    #[error("the committed table has {actual} rows; expected {expected}")]
    Rows { expected: u64, actual: usize },
    #[error("the grouped witness has {actual} classes; expected {expected}")]
    Classes { expected: usize, actual: usize },
    #[error("group {index} has opcode {actual:?}; expected {expected:?}")]
    Opcode {
        index: usize,
        expected: MOpcode,
        actual: MOpcode,
    },
    #[error(
        "{opcode:?} declares {expected} records but has {cycles} cycles and {advice} advice words"
    )]
    Records {
        opcode: MOpcode,
        expected: u64,
        cycles: usize,
        advice: usize,
    },
    #[error("{opcode:?} does not use the public record pointer")]
    Pointer { opcode: MOpcode },
    #[error("{opcode:?} has {actual} pointer digits; expected {expected}")]
    Digits {
        opcode: MOpcode,
        expected: usize,
        actual: usize,
    },
    #[error("{opcode:?} advice at record {record} exceeds its word width")]
    Advice { opcode: MOpcode, record: usize },
    #[error("{opcode:?} digit {chunk} at record {record} is outside its {width}-bit chunk")]
    DigitRange {
        opcode: MOpcode,
        record: usize,
        chunk: usize,
        width: u32,
    },
    #[error("{opcode:?} digit {chunk} at record {record} disagrees with its retained cycle")]
    DigitValue {
        opcode: MOpcode,
        record: usize,
        chunk: usize,
    },
    #[error(transparent)]
    Cycle(#[from] PointerError),
    #[error("the public placement cannot be addressed by the committed table")]
    Geometry,
}

/// Validates every grouped block before changing `rows`, then clears the
/// advice and packed pointer rectangles once and writes each live record at its
/// shared rank: tile local rank `local_start + j` is record `global_start + j`.
/// A wide record's advice above the shared stride goes to its upper slot; with
/// `UpperCells::InWord` it fills the odd cells of its own word, and the
/// placement keeps that word in one 64-bit store. Reserved dead ranks keep zero advice and
/// the affine encoding of pointer zero. Cost is O(rectangle words + records * (1 + d)); no
/// instruction is re-encoded.
/// The committed record-and-pointer relation must authenticate the written pointer
/// relations against the original root.
pub fn write(
    rows: &mut [BitsRow],
    placement: &RecordPlacement,
    grouped: &[GroupedBlock<'_>],
) -> Result<(), WriteError> {
    let blocks = validate(rows.len(), placement, grouped)?;
    write_blocks(rows, placement, false, |opcode| {
        blocks[opcode as usize].map(|block| (block.cycles, block.advice))
    })
}

pub(crate) fn write_retained(
    rows: &mut [BitsRow],
    placement: &RecordPlacement,
    records: &IntegerRecords,
) -> Result<(), WriteError> {
    write_retained_with_clear(rows, placement, records, false)
}

pub(crate) fn write_retained_cleared(
    rows: &mut [BitsRow],
    placement: &RecordPlacement,
    records: &IntegerRecords,
) -> Result<(), WriteError> {
    write_retained_with_clear(rows, placement, records, true)
}

fn validate_retained(
    total_rows: usize,
    placement: &RecordPlacement,
    records: &IntegerRecords,
) -> Result<(), WriteError> {
    check_rows(total_rows, placement)?;
    if let Some(pointer) = placement.pointer() {
        MOpcode::ALL
            .par_iter()
            .zip(placement.counts().par_iter())
            .try_for_each(|(&opcode, &expected)| {
                let cycles = records.cycles(opcode);
                let advice = records.advice(opcode);
                if cycles.len() as u64 != expected || advice.len() != cycles.len() {
                    return Err(WriteError::Records {
                        opcode,
                        expected,
                        cycles: cycles.len(),
                        advice: advice.len(),
                    });
                }
                validate_advice(opcode, advice)?;
                if let Some(error) = cycles
                    .par_iter()
                    .find_map_first(|&cycle| pointer.check(u64::from(cycle)).err())
                {
                    return Err(error.into());
                }
                Ok(())
            })?;
    }
    Ok(())
}

fn write_retained_with_clear(
    rows: &mut [BitsRow],
    placement: &RecordPlacement,
    records: &IntegerRecords,
    already_clear: bool,
) -> Result<(), WriteError> {
    validate_retained(rows.len(), placement, records)?;
    write_blocks(rows, placement, already_clear, |opcode| {
        Some((records.cycles(opcode), records.advice(opcode)))
    })
}

pub(crate) fn collect_retained_cleared_jobs<'a>(
    total_rows: usize,
    placement: &'a RecordPlacement,
    records: &'a IntegerRecords,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), WriteError> {
    validate_retained(total_rows, placement, records)?;
    let (Some((advice, packed)), Some(pointer)) = (placement.record_rects(), placement.pointer())
    else {
        return Ok(());
    };
    let layout = placement.advice().ok_or(WriteError::Geometry)?;
    let upper = placement.upper_rects();
    if layout.upper_ranks() != 0 && upper.is_none() {
        return Err(WriteError::Geometry);
    }
    let mut tile_vec = Vec::with_capacity(placement.tiles().len());
    for tile in placement.tiles() {
        let cycles = records.cycles(tile.class_id);
        let advice_words = records.advice(tile.class_id);
        let start = usize::try_from(tile.local_start).map_err(|_| WriteError::Geometry)?;
        let end = start + (1usize << tile.log_size);
        tile_vec.push(TileInput {
            rank: tile.global_start,
            advice: advice_words.get(start..end).ok_or(WriteError::Geometry)?,
            cycles: cycles.get(start..end).ok_or(WriteError::Geometry)?,
        });
    }
    let max_rank = tile_vec.iter().map(|tile| tile.end()).max().unwrap_or(0);
    let tiles = Arc::new(tile_vec);
    for &span in advice.spans() {
        let span_cap = 1_u64
            .checked_shl(span.log_records)
            .ok_or(WriteError::Geometry)?;
        let live_records = max_rank.saturating_sub(span.first).min(span_cap) as usize;
        if live_records == 0 {
            continue;
        }
        let rows_per_record = 1usize << span.log_width.saturating_sub(span.rect.log_columns);
        let live_rows = live_row_count(span.rect.log_columns, span.log_width, live_records)
            .ok_or(WriteError::Geometry)?;
        let local = Rect {
            row: 0,
            ..span.rect
        };
        let width = 1_u32 << span.log_width;
        let tiles = Arc::clone(&tiles);
        let job = BandJob::new_live(
            total_rows,
            span.rect,
            rows_per_record,
            live_rows,
            move |rows, first_row| {
                write_span_slice(
                    rows,
                    local,
                    span,
                    &tiles,
                    first_row,
                    |rows, rect, tile, records, cell| {
                        write_advice_tile(rows, rect, tile, records, cell, width, |word| {
                            layout.shared_word(word)
                        })
                    },
                )
                .map_err(failure)
            },
        )
        .ok_or(WriteError::Geometry)?;
        jobs.push(job);
    }
    for spans in packed.spans().chunk_by(|a, b| a.offset == b.offset) {
        let span = spans.first().ok_or(WriteError::Geometry)?;
        let columns = span.offset..span.offset + (1 << span.log_width);
        let runs: Arc<Vec<_>> = Arc::new(
            pointer
                .packed_chunks()
                .scan(0, |shift, (offset, width)| {
                    let mask = (1u32 << width) - 1;
                    let chunk = (*shift, offset as u64, mask);
                    *shift += width;
                    Some(chunk)
                })
                .filter_map(|(shift, offset, mask)| {
                    let first = columns.start.max(offset);
                    let end = columns.end.min(offset + u64::from(mask));
                    (first < end).then(|| {
                        (
                            shift,
                            mask,
                            (first - offset + 1) as u32,
                            (end - offset + 1) as u32,
                            first - columns.start,
                        )
                    })
                })
                .collect(),
        );
        for &span in spans {
            let span_cap = 1_u64
                .checked_shl(span.log_records)
                .ok_or(WriteError::Geometry)?;
            let live_records = max_rank.saturating_sub(span.first).min(span_cap) as usize;
            if live_records == 0 {
                continue;
            }
            let rows_per_record = 1usize << span.log_width.saturating_sub(span.rect.log_columns);
            let live_rows = live_row_count(span.rect.log_columns, span.log_width, live_records)
                .ok_or(WriteError::Geometry)?;
            let local = Rect {
                row: 0,
                ..span.rect
            };
            let stride = 1_u64 << span.log_width;
            let tiles = Arc::clone(&tiles);
            let runs = Arc::clone(&runs);
            let job = BandJob::new_live(
                total_rows,
                span.rect,
                rows_per_record,
                live_rows,
                move |rows, first_row| {
                    write_span_slice(
                        rows,
                        local,
                        span,
                        &tiles,
                        first_row,
                        |rows, rect, tile, records, cell| {
                            write_pointer_tile(rows, rect, tile, records, cell, stride, &runs)
                        },
                    )
                    .map_err(failure)
                },
            )
            .ok_or(WriteError::Geometry)?;
            jobs.push(job);
        }
    }
    if let Some(upper) = upper {
        let upper_tiles: Arc<Vec<_>> = Arc::new(
            tiles
                .iter()
                .filter_map(|tile| {
                    let rank = layout.upper_rank(tile.rank)?;
                    Some(TileInput { rank, ..*tile })
                })
                .collect(),
        );
        let max_upper_rank = upper_tiles.iter().map(|tile| tile.end()).max().unwrap_or(0);
        let shared_log_stride = layout.shared_log_stride();
        for &span in upper.spans() {
            let span_cap = 1_u64
                .checked_shl(span.log_records)
                .ok_or(WriteError::Geometry)?;
            let live_records = max_upper_rank.saturating_sub(span.first).min(span_cap) as usize;
            if live_records == 0 {
                continue;
            }
            let rows_per_record = 1usize << span.log_width.saturating_sub(span.rect.log_columns);
            let live_rows = live_row_count(span.rect.log_columns, span.log_width, live_records)
                .ok_or(WriteError::Geometry)?;
            let local = Rect {
                row: 0,
                ..span.rect
            };
            let width = 1_u32 << span.log_width;
            let upper_tiles = Arc::clone(&upper_tiles);
            let job = BandJob::new_live(
                total_rows,
                span.rect,
                rows_per_record,
                live_rows,
                move |rows, first_row| {
                    write_span_slice(
                        rows,
                        local,
                        span,
                        &upper_tiles,
                        first_row,
                        |rows, rect, tile, records, cell| {
                            write_advice_tile(rows, rect, tile, records, cell, width, |word| {
                                word.checked_shr(1 << shared_log_stride).unwrap_or(0)
                            })
                        },
                    )
                    .map_err(failure)
                },
            )
            .ok_or(WriteError::Geometry)?;
            jobs.push(job);
        }
    }
    Ok(())
}

fn write_blocks<'a>(
    rows: &mut [BitsRow],
    placement: &RecordPlacement,
    already_clear: bool,
    source: impl Fn(MOpcode) -> Option<(&'a [u32], &'a [u64])>,
) -> Result<(), WriteError> {
    let (Some((advice, packed)), Some(pointer)) = (placement.record_rects(), placement.pointer())
    else {
        return Ok(());
    };
    let layout = placement.advice().ok_or(WriteError::Geometry)?;
    let upper = placement.upper_rects();
    if layout.upper_ranks() != 0 && upper.is_none() {
        return Err(WriteError::Geometry);
    }
    let mut tiles = Vec::with_capacity(placement.tiles().len());
    for tile in placement.tiles() {
        let (cycles, advice) = source(tile.class_id).ok_or(WriteError::Geometry)?;
        let start = usize::try_from(tile.local_start).map_err(|_| WriteError::Geometry)?;
        let end = start + (1usize << tile.log_size);
        tiles.push(TileInput {
            rank: tile.global_start,
            advice: advice.get(start..end).ok_or(WriteError::Geometry)?,
            cycles: cycles.get(start..end).ok_or(WriteError::Geometry)?,
        });
    }
    write_advice_with_clear(rows, advice.spans(), &tiles, already_clear, |word| {
        layout.shared_word(word)
    })?;
    let mut runs = Vec::with_capacity(pointer.widths().len());
    for spans in packed.spans().chunk_by(|a, b| a.offset == b.offset) {
        let span = spans.first().ok_or(WriteError::Geometry)?;
        let columns = span.offset..span.offset + (1 << span.log_width);
        runs.clear();
        runs.extend(
            pointer
                .packed_chunks()
                .scan(0, |shift, (offset, width)| {
                    let mask = (1u32 << width) - 1;
                    let chunk = (*shift, offset as u64, mask);
                    *shift += width;
                    Some(chunk)
                })
                .filter_map(|(shift, offset, mask)| {
                    let first = columns.start.max(offset);
                    let end = columns.end.min(offset + u64::from(mask));
                    (first < end).then(|| {
                        (
                            shift,
                            mask,
                            (first - offset + 1) as u32,
                            (end - offset + 1) as u32,
                            first - columns.start,
                        )
                    })
                }),
        );
        for &span in spans {
            let stride = 1_u64 << span.log_width;
            write_span(
                rows,
                span,
                &tiles,
                already_clear,
                |rows, rect, tile, records, cell| {
                    write_pointer_tile(rows, rect, tile, records, cell, stride, &runs)
                },
            )?;
        }
    }
    if let Some(upper) = upper {
        tiles.retain_mut(|tile| {
            let Some(rank) = layout.upper_rank(tile.rank) else {
                return false;
            };
            tile.rank = rank;
            true
        });
        write_advice_with_clear(rows, upper.spans(), &tiles, already_clear, |word| {
            word.checked_shr(1 << layout.shared_log_stride())
                .unwrap_or(0)
        })?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TileInput<'a> {
    rank: u64,
    advice: &'a [u64],
    cycles: &'a [u32],
}

impl TileInput<'_> {
    fn end(self) -> u64 {
        self.rank + self.advice.len() as u64
    }
}

#[cfg(test)]
fn write_advice(
    rows: &mut [BitsRow],
    spans: &[RecordSpan],
    tiles: &[TileInput<'_>],
    value: impl Fn(u64) -> u64 + Sync,
) -> Result<(), WriteError> {
    write_advice_with_clear(rows, spans, tiles, false, value)
}

fn write_advice_tile(
    rows: &mut [BitsRow],
    rect: Rect,
    tile: TileInput<'_>,
    records: Range<usize>,
    mut cell: u64,
    width: u32,
    value: impl Fn(u64) -> u64,
) -> Result<(), WriteError> {
    if width == 64 && rect.log_columns >= 6 && rect.column.is_multiple_of(64) {
        let col_bits = rect.log_columns;
        let col_mask = (1_u64 << col_bits) - 1;
        let col_base = rect.column;
        for &word in &tile.advice[records] {
            let v = value(word);
            if v != 0 {
                #[cfg(test)]
                WORD_UPDATES.with(|updates| updates.set(updates.get() + 1));
                let row = (cell >> col_bits) as usize;
                let col = col_base + (cell & col_mask) as usize;
                let target = rows
                    .get_mut(row)
                    .and_then(|row| row.get_mut(col / 64))
                    .ok_or(WriteError::Geometry)?;
                *target |= v;
            }
            cell += 64;
        }
        return Ok(());
    }
    if width == 64 && rect.log_columns < 6 && rect.column % 64 + (1_usize << rect.log_columns) <= 64
    {
        let cols = 1_usize << rect.log_columns;
        let mask = (1_u64 << cols) - 1;
        let rows_per_word = 64 / cols;
        let word_col = rect.column / 64;
        let bit_shift = rect.column % 64;
        for &word in &tile.advice[records] {
            let mut rest = value(word);
            if rest != 0 {
                let row_base = (cell >> rect.log_columns) as usize;
                for r in 0..rows_per_word {
                    let chunk = rest & mask;
                    if chunk != 0 {
                        let target = rows
                            .get_mut(row_base + r)
                            .and_then(|row| row.get_mut(word_col))
                            .ok_or(WriteError::Geometry)?;
                        *target |= chunk << bit_shift;
                    }
                    rest >>= cols;
                }
            }
            cell += 64;
        }
        return Ok(());
    }
    for &word in &tile.advice[records] {
        write_word(rows, rect, cell, value(word), width)?;
        cell += u64::from(width);
    }
    Ok(())
}

fn write_pointer_tile(
    rows: &mut [BitsRow],
    rect: Rect,
    tile: TileInput<'_>,
    records: Range<usize>,
    mut cell: u64,
    stride: u64,
    runs: &[(u32, u32, u32, u32, u64)],
) -> Result<(), WriteError> {
    let col_bits = rect.log_columns;
    let col_mask = (1_u64 << col_bits) - 1;
    let col_base = rect.column;
    for &cycle in &tile.cycles[records] {
        for &(shift, mask, lo, hi, start) in runs {
            let digit = (cycle >> shift) & mask;
            if !(lo..hi).contains(&digit) {
                continue;
            }
            let idx = cell + start + u64::from(digit - lo);
            let row = (idx >> col_bits) as usize;
            let col = col_base + (idx & col_mask) as usize;
            let word = rows
                .get_mut(row)
                .and_then(|row| row.get_mut(col / 64))
                .ok_or(WriteError::Geometry)?;
            *word |= 1u64 << (col % 64);
        }
        cell += stride;
    }
    Ok(())
}

fn write_advice_with_clear(
    rows: &mut [BitsRow],
    spans: &[RecordSpan],
    tiles: &[TileInput<'_>],
    already_clear: bool,
    value: impl Fn(u64) -> u64 + Sync,
) -> Result<(), WriteError> {
    for &span in spans {
        let width = 1 << span.log_width;
        write_span(
            rows,
            span,
            tiles,
            already_clear,
            |rows, rect, tile, records, cell| {
                write_advice_tile(rows, rect, tile, records, cell, width, &value)
            },
        )?;
    }
    Ok(())
}

fn write_span_slice(
    rows: &mut [BitsRow],
    rect: Rect,
    span: RecordSpan,
    tiles: &[TileInput<'_>],
    first_row: usize,
    write: impl Fn(&mut [BitsRow], Rect, TileInput<'_>, Range<usize>, u64) -> Result<(), WriteError>,
) -> Result<(), WriteError> {
    let first_rank = span.first + (((first_row as u64) << rect.log_columns) >> span.log_width);
    let end_rank = first_rank + (((rows.len() as u64) << rect.log_columns) >> span.log_width);
    let first_tile = tiles.partition_point(|tile| tile.end() <= first_rank);
    for &tile in &tiles[first_tile..] {
        if tile.rank >= end_rank {
            break;
        }
        let first = first_rank.max(tile.rank);
        let end = end_rank.min(tile.end());
        let records = (first - tile.rank) as usize..(end - tile.rank) as usize;
        let cell = (first - first_rank) << span.log_width;
        write(rows, rect, tile, records, cell)?;
    }
    Ok(())
}

fn write_span(
    rows: &mut [BitsRow],
    span: RecordSpan,
    tiles: &[TileInput<'_>],
    already_clear: bool,
    write: impl Fn(&mut [BitsRow], Rect, TileInput<'_>, Range<usize>, u64) -> Result<(), WriteError>
        + Sync,
) -> Result<(), WriteError> {
    let write_records = |rows: &mut [BitsRow], rect: Rect, first_row: usize| {
        write_span_slice(rows, rect, span, tiles, first_row, &write)
    };
    let rows_per_record = 1usize << span.log_width.saturating_sub(span.rect.log_columns);
    edit_rectangle_with_clear(
        rows,
        span.rect,
        rows_per_record,
        already_clear,
        write_records,
    )
}

/// Checks the grouped blocks against the public counts and pointer and returns
/// them indexed by opcode.
fn validate<'g, 'a>(
    rows: usize,
    placement: &RecordPlacement,
    grouped: &'g [GroupedBlock<'a>],
) -> Result<[Option<&'g GroupedBlock<'a>>; MOpcode::ALL.len()], WriteError> {
    check_rows(rows, placement)?;
    let mut present = MOpcode::ALL
        .into_iter()
        .zip(placement.counts())
        .filter(|&(_, &live)| live != 0);
    let classes = present.clone().count();
    if classes != grouped.len() {
        return Err(WriteError::Classes {
            expected: classes,
            actual: grouped.len(),
        });
    }
    let mut blocks = [None; MOpcode::ALL.len()];
    for (index, block) in grouped.iter().enumerate() {
        let (opcode, &live) = present.next().ok_or(WriteError::Geometry)?;
        if opcode != block.opcode {
            return Err(WriteError::Opcode {
                index,
                expected: opcode,
                actual: block.opcode,
            });
        }
        if u64::try_from(block.live()).ok() != Some(live) || block.advice.len() != block.live() {
            return Err(WriteError::Records {
                opcode,
                expected: live,
                cycles: block.live(),
                advice: block.advice.len(),
            });
        }
        if Some(&block.pointer) != placement.pointer() {
            return Err(WriteError::Pointer { opcode });
        }
        let chunks = block.pointer.widths().len();
        let expected = block
            .live()
            .checked_mul(chunks)
            .ok_or(WriteError::Geometry)?;
        if block.pointer_digits.len() != expected {
            return Err(WriteError::Digits {
                opcode,
                expected,
                actual: block.pointer_digits.len(),
            });
        }
        validate_advice(opcode, block.advice)?;
        if let Some(error) = block
            .cycles
            .par_iter()
            .zip(block.pointer_digits.par_chunks_exact(chunks))
            .enumerate()
            .find_map_first(|(record, (&cycle, digits))| {
                validate_digits(block, record, cycle, digits).err()
            })
        {
            return Err(error);
        }
        if let Some(slot) = blocks.get_mut(opcode as usize) {
            *slot = Some(block);
        }
    }
    Ok(blocks)
}

fn check_rows(rows: usize, placement: &RecordPlacement) -> Result<(), WriteError> {
    let expected = 1u64 << placement.geometry().log_rows();
    if u64::try_from(rows).ok() != Some(expected) {
        return Err(WriteError::Rows {
            expected,
            actual: rows,
        });
    }
    Ok(())
}

fn validate_advice(opcode: MOpcode, advice: &[u64]) -> Result<(), WriteError> {
    let mask = opcode.width().mask();
    if let Some((record, _)) = advice
        .par_iter()
        .enumerate()
        .find_first(|&(_, &word)| word & !mask != 0)
    {
        return Err(WriteError::Advice { opcode, record });
    }
    Ok(())
}

fn validate_digits(
    block: &GroupedBlock<'_>,
    record: usize,
    cycle: u32,
    digits: &[u16],
) -> Result<(), WriteError> {
    let expected = block.pointer.digit_iter(u64::from(cycle))?;
    for (chunk, ((&digit, &width), expected)) in digits
        .iter()
        .zip(block.pointer.widths())
        .zip(expected)
        .enumerate()
    {
        if u32::from(digit) >> width != 0 {
            return Err(WriteError::DigitRange {
                opcode: block.opcode,
                record,
                chunk,
                width,
            });
        }
        if u32::from(digit) != expected {
            return Err(WriteError::DigitValue {
                opcode: block.opcode,
                record,
                chunk,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
fn edit_rectangle(
    rows: &mut [BitsRow],
    rect: Rect,
    write: impl Fn(&mut [BitsRow], Rect, usize) -> Result<(), WriteError> + Sync,
) -> Result<(), WriteError> {
    edit_rectangle_with_clear(rows, rect, 1, false, write)
}

fn edit_rectangle_with_clear(
    rows: &mut [BitsRow],
    rect: Rect,
    rows_per_record: usize,
    already_clear: bool,
    write: impl Fn(&mut [BitsRow], Rect, usize) -> Result<(), WriteError> + Sync,
) -> Result<(), WriteError> {
    let start = usize::try_from(rect.row).map_err(|_| WriteError::Geometry)?;
    let height = 1usize
        .checked_shl(rect.log_rows)
        .ok_or(WriteError::Geometry)?;
    let end = start.checked_add(height).ok_or(WriteError::Geometry)?;
    let rows = rows.get_mut(start..end).ok_or(WriteError::Geometry)?;
    let local = Rect { row: 0, ..rect };
    // Each task starts at cell zero of its first rank, even when a record spans rows.
    let task_rows = (rows.len() / (rayon::current_num_threads().max(1) * 4))
        .clamp(256, 4096)
        .next_multiple_of(rows_per_record);
    let edit = |(task, rows): (usize, &mut [BitsRow])| {
        if !already_clear {
            clear_rows(rows, local)?;
        }
        write(rows, local, task * task_rows)
    };
    if rows.len() <= task_rows {
        edit((0, rows))
    } else {
        rows.par_chunks_mut(task_rows)
            .enumerate()
            .try_for_each(edit)
    }
}

fn clear_rows(rows: &mut [BitsRow], rect: Rect) -> Result<(), WriteError> {
    let columns = 1usize
        .checked_shl(rect.log_columns)
        .ok_or(WriteError::Geometry)?;
    let first = rect.column / u64::BITS as usize;
    if columns < u64::BITS as usize {
        let mask =
            (u64::MAX >> (u64::BITS as usize - columns)) << (rect.column % u64::BITS as usize);
        for row in rows {
            let word = row.get_mut(first).ok_or(WriteError::Geometry)?;
            *word &= !mask;
        }
    } else {
        let last = first
            .checked_add(columns / u64::BITS as usize)
            .ok_or(WriteError::Geometry)?;
        for row in rows {
            row.get_mut(first..last)
                .ok_or(WriteError::Geometry)?
                .fill(0);
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static WORD_UPDATES: Cell<usize> = const { Cell::new(0) };
}

fn write_word(
    rows: &mut [BitsRow],
    rect: Rect,
    mut index: u64,
    mut value: u64,
    mut remaining: u32,
) -> Result<(), WriteError> {
    let columns = 1u64 << rect.log_columns;
    while value != 0 && remaining != 0 {
        #[cfg(test)]
        WORD_UPDATES.with(|updates| updates.set(updates.get() + 1));
        let (column, row) = rect.cell(index);
        let take = remaining
            .min(u64::BITS - (column % u64::BITS as usize) as u32)
            .min((columns - (index & (columns - 1))) as u32);
        let word = rows
            .get_mut(usize::try_from(row).map_err(|_| WriteError::Geometry)?)
            .and_then(|row| row.get_mut(column / u64::BITS as usize))
            .ok_or(WriteError::Geometry)?;
        *word |= (value & (u64::MAX >> (u64::BITS - take))) << (column % u64::BITS as usize);
        remaining -= take;
        if take == u64::BITS {
            break;
        }
        value >>= take;
        index += u64::from(take);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
