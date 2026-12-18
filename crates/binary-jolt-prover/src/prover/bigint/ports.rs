//! The CPU scatter of port-mode Xbigint classes onto their placed tiles
//! (`docs/book/src/protocol/bitz.md`): advice, the call pointer
//! naming the call itself, each RAM base and the written port's `Δ_C`.

use super::{
    collect_advice_jobs, collect_pointer_jobs, set_word, write_advice, write_pointer,
    write_rect_parallel,
};
use crate::bitz::front::shape;
use crate::bitz::piop::BigintRows;
use crate::error::BinaryJoltProverError;
use crate::family::scatter::{band_record_range, live_row_count, BandJob};
use crate::family::BigintRecords;
use crate::stages::link::ports::PortRecord;
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_isa::{BigintFlavour, PortCall, PortCycle};
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintPlacement, BigintPortTiles};
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::stages::reduce::ports::WordSource;
use std::array;
use std::ops::Range;
use std::sync::Arc;

/// Verifies `counts` against `placement.counts()` before any host or device scatter.
pub fn check_port_counts(
    placement: &BigintPlacement,
    counts: &BigintCounts,
) -> Result<(), BinaryJoltProverError> {
    if placement.counts() != counts {
        return Err(shape());
    }
    Ok(())
}

/// Resolves a placed bigint class ordinal to its ISA flavour.
pub fn class_flavour(class: &BigintClassPlacement) -> Result<BigintFlavour, BinaryJoltProverError> {
    u8::try_from(class.ordinal())
        .ok()
        .and_then(BigintFlavour::from_index)
        .ok_or_else(shape)
}

/// Writes every port-mode class of `placement`: `rows[e]` and `records[e]`
/// hold class `e`'s arithmetic rows and port records, one per live record in
/// call order. Padding records keep zero cells. Every supplied class, placed
/// or not, must match `placement.counts()` before anything is written.
pub fn write(
    committed: &mut [BitsRow],
    placement: &BigintPlacement,
    rows: &[BigintRows],
    records: &[Vec<PortRecord>],
) -> Result<(), BinaryJoltProverError> {
    let counts = placement.counts();
    let classes = counts.len().max(rows.len()).max(records.len());
    let supplied = |e: usize| {
        let rows = rows.get(e).map_or(0, BigintRows::len);
        let records = records.get(e).map_or(0, Vec::len);
        (rows as u64, records as u64)
    };
    if (0..classes).any(|e| {
        let live = counts.get(e).copied().unwrap_or(0);
        supplied(e) != (live, live)
    }) {
        return Err(shape());
    }
    for class in placement.classes() {
        let tiles = class.ports().ok_or_else(shape)?;
        let rows = rows.get(class.ordinal()).ok_or_else(shape)?;
        let records = records.get(class.ordinal()).ok_or_else(shape)?;
        write_class(committed, class, tiles, rows, records)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(in crate::prover) struct PortClass {
    pub live: usize,
    writer: usize,
}

pub(in crate::prover) type PortClasses = [Option<PortClass>; BIGINT_CLASSES];

pub(in crate::prover) fn port_classes(
    placement: &BigintPlacement,
) -> Result<PortClasses, BinaryJoltProverError> {
    let mut classes = [None; BIGINT_CLASSES];
    for class in placement.ported() {
        let slot = classes.get_mut(class.ordinal()).ok_or_else(shape)?;
        *slot = Some(PortClass {
            live: usize::try_from(class.live()).map_err(|_| shape())?,
            writer: class.ports().ok_or_else(shape)?.writer(),
        });
    }
    Ok(classes)
}

impl BigintRecords {
    /// Commitment and batch preparation use the same per-class cycle order
    /// as the link records, established by `place_calls`.
    pub(in crate::prover) fn port_records(
        &self,
        classes: &PortClasses,
    ) -> Result<Vec<Vec<PortRecord>>, BinaryJoltProverError> {
        group_records(
            self.witness.port_calls().iter(),
            self.witness.layout.lowest_address(),
            classes,
            &self.pointers,
        )
    }
}

fn group_records<'a>(
    calls: impl Iterator<Item = &'a PortCycle>,
    lowest: u64,
    classes: &PortClasses,
    pointers: &[Vec<usize>; BIGINT_CLASSES],
) -> Result<Vec<Vec<PortRecord>>, BinaryJoltProverError> {
    let mut records: Vec<_> = pointers
        .iter()
        .map(|cycles| Vec::with_capacity(cycles.len()))
        .collect();
    for call in calls {
        let PortCall::Bigint(flavour) = call.call else {
            continue;
        };
        let ordinal = usize::from(flavour.index());
        let class = classes.get(ordinal).copied().flatten().ok_or_else(shape)?;
        let group = records.get_mut(ordinal).ok_or_else(shape)?;
        let cycle = pointers
            .get(ordinal)
            .and_then(|cycles| cycles.get(group.len()))
            .ok_or_else(shape)?;
        if *cycle != call.cycle {
            return Err(shape());
        }
        let bases = (call.ports.iter())
            .map(|port| {
                (port.first_address.checked_sub(lowest))
                    .filter(|offset| offset % 8 == 0)
                    .and_then(|offset| usize::try_from(offset / 8).ok())
                    .ok_or_else(shape)
            })
            .collect::<Result<_, _>>()?;
        let deltas = (call.ports.get(class.writer))
            .and_then(|port| port.xor_deltas.clone())
            .ok_or_else(shape)?;
        group.push(PortRecord {
            flavour: Some(0),
            cycle: *cycle,
            bases,
            words: vec![(WordSource::Increment(class.writer), deltas.into())],
        });
    }
    for ((group, cycles), class) in records.iter().zip(pointers).zip(classes) {
        if group.len() != cycles.len() || group.len() != class.map_or(0, |class| class.live) {
            return Err(shape());
        }
    }
    Ok(records)
}

/// Collects validated row-band scatter jobs for every port-mode class directly
/// from the witness's traced port calls without allocating intermediate [`PortRecord`]s.
pub(super) fn collect_witness_jobs<'a>(
    total_rows: usize,
    placement: &'a BigintPlacement,
    records: &'a BigintRecords,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    let classes = port_classes(placement)?;
    let mut grouped: [Vec<&'a PortCycle>; BIGINT_CLASSES] = array::from_fn(|ordinal| {
        Vec::with_capacity(records.pointers.get(ordinal).map_or(0, Vec::len))
    });
    for call in records.witness.port_calls() {
        let PortCall::Bigint(flavour) = call.call else {
            continue;
        };
        let ordinal = usize::from(flavour.index());
        let _ = classes.get(ordinal).copied().flatten().ok_or_else(shape)?;
        let group = grouped.get_mut(ordinal).ok_or_else(shape)?;
        let cycle = records
            .pointers
            .get(ordinal)
            .and_then(|cycles| cycles.get(group.len()))
            .ok_or_else(shape)?;
        if *cycle != call.cycle {
            return Err(shape());
        }
        group.push(call);
    }
    let counts = placement.counts();
    for ((ordinal, (group, cycles)), class) in grouped
        .iter()
        .zip(&records.pointers)
        .enumerate()
        .zip(&classes)
    {
        let live = counts.get(ordinal).copied().unwrap_or(0);
        let row_len = records.rows.get(ordinal).map_or(0, BigintRows::len);
        if group.len() != cycles.len()
            || group.len() != class.map_or(0, |class| class.live)
            || group.len() as u64 != live
            || row_len as u64 != live
        {
            return Err(shape());
        }
    }
    let lowest = records.witness.layout.lowest_address();
    let mut grouped = grouped.map(Some);
    for class in placement.classes() {
        let tiles = class.ports().ok_or_else(shape)?;
        let ordinal = class.ordinal();
        let rows = records.rows.get(ordinal).ok_or_else(shape)?;
        let class_calls = Arc::new(
            grouped
                .get_mut(ordinal)
                .and_then(Option::take)
                .ok_or_else(shape)?,
        );
        collect_class_call_jobs(total_rows, class, tiles, rows, class_calls, lowest, jobs)?;
    }
    Ok(())
}

fn collect_class_call_jobs<'a>(
    total_rows: usize,
    class: &'a BigintClassPlacement,
    tiles: &'a BigintPortTiles,
    rows: &'a BigintRows,
    calls: Arc<Vec<&'a PortCycle>>,
    lowest: u64,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    let calls_len = calls.len();
    collect_advice_jobs(total_rows, class, rows, jobs)?;
    let cycle = class.pointer().ok_or_else(shape)?;
    let cycle_words: Vec<u64> = calls.iter().map(|call| call.cycle as u64).collect();
    collect_pointer_jobs(
        total_rows,
        cycle,
        calls_len,
        move |idx| cycle_words.get(idx).copied().ok_or_else(shape),
        jobs,
    )?;
    let expected_ports = tiles.bases().len();
    if expected_ports == 0 && calls.iter().any(|call| !call.ports.is_empty()) {
        return Err(shape());
    }
    for (port_idx, base) in tiles.bases().iter().enumerate() {
        let mut base_words = Vec::with_capacity(calls_len);
        for &call in calls.as_slice() {
            if call.ports.len() != expected_ports {
                return Err(shape());
            }
            let address = call.ports.get(port_idx).ok_or_else(shape)?.first_address;
            let word = address
                .checked_sub(lowest)
                .filter(|offset| offset.is_multiple_of(8))
                .and_then(|offset| usize::try_from(offset / 8).ok())
                .map(|word| word as u64)
                .ok_or_else(shape)?;
            base_words.push(word);
        }
        collect_pointer_jobs(
            total_rows,
            base,
            calls_len,
            move |idx| base_words.get(idx).copied().ok_or_else(shape),
            jobs,
        )?;
    }
    collect_delta_jobs(total_rows, class.capacity(), tiles, calls, jobs)
}

fn collect_delta_jobs<'a>(
    total_rows: usize,
    capacity: u64,
    tiles: &'a BigintPortTiles,
    calls: Arc<Vec<&'a PortCycle>>,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    let calls_len = calls.len();
    let lane_shift = 6 + tiles.lane_bits();
    let expected_words = tiles.words();
    let writer = tiles.writer();
    for (span, (start, log)) in ranges(capacity).enumerate() {
        let start_idx = start as usize;
        let end_idx = (start_idx + (1_usize << log)).min(calls_len);
        if start_idx >= end_idx {
            continue;
        }
        let span_len = end_idx - start_idx;
        let rect = *tiles.deltas().get(span).ok_or_else(shape)?;
        if rect.log_columns > 8 {
            return Err(shape());
        }
        let rows_per_record = 1_usize << lane_shift.saturating_sub(rect.log_columns);
        let live_rows = live_row_count(rect.log_columns, lane_shift, span_len).ok_or_else(shape)?;
        let local = Rect { row: 0, ..rect };
        let delta_calls = Arc::clone(&calls);
        let job = BandJob::new_live(
            total_rows,
            rect,
            rows_per_record,
            live_rows,
            move |rows_slice, first_row| {
                let range = band_record_range(
                    local.log_columns,
                    lane_shift,
                    first_row,
                    rows_slice.len(),
                    span_len,
                );
                if range.is_empty() {
                    return Ok(());
                }
                write_delta_range(
                    rows_slice,
                    local,
                    lane_shift,
                    expected_words,
                    start_idx + range.start..start_idx + range.end,
                    |idx| {
                        delta_calls
                            .get(idx)
                            .and_then(|call| call.ports.get(writer))
                            .and_then(|port| port.xor_deltas.as_deref())
                            .ok_or_else(shape)
                    },
                )
            },
        )
        .ok_or_else(shape)?;
        jobs.push(job);
    }
    Ok(())
}

fn write_class(
    committed: &mut [BitsRow],
    class: &BigintClassPlacement,
    tiles: &BigintPortTiles,
    rows: &BigintRows,
    records: &[PortRecord],
) -> Result<(), BinaryJoltProverError> {
    write_advice(committed, class, rows)?;
    let cycle = class.pointer().ok_or_else(shape)?;
    let expected_ports = tiles.bases().len();
    if records
        .iter()
        .any(|port| port.bases.len() != expected_ports)
    {
        return Err(shape());
    }
    write_pointer(committed, cycle, records, |port| Ok(port.cycle as u64))?;
    for (port_idx, base) in tiles.bases().iter().enumerate() {
        write_pointer(committed, base, records, |port| {
            port.bases
                .get(port_idx)
                .map(|&address| address as u64)
                .ok_or_else(shape)
        })?;
    }
    let source = WordSource::Increment(tiles.writer());
    write_deltas(committed, class.capacity(), tiles, records, |port| {
        port.words
            .iter()
            .find(|(other, _)| *other == source)
            .map(|(_, words)| words.as_ref())
            .ok_or_else(shape)
    })
}

fn write_delta_range<'a>(
    rows_slice: &mut [BitsRow],
    local: Rect,
    lane_shift: u32,
    expected_words: usize,
    indices: Range<usize>,
    words_at: impl Fn(usize) -> Result<&'a [u64], BinaryJoltProverError>,
) -> Result<(), BinaryJoltProverError> {
    if local.log_columns >= 6 {
        for (local_idx, idx) in indices.enumerate() {
            let words = words_at(idx)?;
            if words.len() != expected_words {
                return Err(shape());
            }
            let first = (local_idx as u64) << lane_shift;
            for (lane, &word) in words.iter().enumerate() {
                if word != 0 {
                    set_word(rows_slice, local.cell(first + ((lane as u64) << 6)), word)?;
                }
            }
        }
        return Ok(());
    }
    if local.column % 64 + (1_usize << local.log_columns) <= 64 {
        let cols = 1_usize << local.log_columns;
        let mask = (1_u64 << cols) - 1;
        let rows_per_word = 64 / cols;
        let word_col = local.column / 64;
        let bit_shift = local.column % 64;
        for (local_idx, idx) in indices.enumerate() {
            let words = words_at(idx)?;
            if words.len() != expected_words {
                return Err(shape());
            }
            let first = (local_idx as u64) << lane_shift;
            for (lane, &word) in words.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let row_base = ((first + ((lane as u64) << 6)) >> local.log_columns) as usize;
                let mut rest = word;
                for r in 0..rows_per_word {
                    let chunk = rest & mask;
                    if chunk != 0 {
                        let target = rows_slice
                            .get_mut(row_base + r)
                            .and_then(|row| row.get_mut(word_col))
                            .ok_or_else(shape)?;
                        *target |= chunk << bit_shift;
                    }
                    rest >>= cols;
                }
            }
        }
        return Ok(());
    }
    for (local_idx, idx) in indices.enumerate() {
        let words = words_at(idx)?;
        if words.len() != expected_words {
            return Err(shape());
        }
        let first = (local_idx as u64) << lane_shift;
        for (lane, &word) in words.iter().enumerate() {
            let offset = first + ((lane as u64) << 6);
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as u64;
                w &= w - 1;
                let cell = local.cell(offset + bit);
                set_word(rows_slice, cell, 1 << (cell.0 % 64))?;
            }
        }
    }
    Ok(())
}

/// Lane `ℓ` of record `g` at local index `64·(ℓ + 2^ν g)`: one 64-bit store
/// per word when the rectangle has at least 64 columns.
fn write_deltas<T, F>(
    committed: &mut [BitsRow],
    capacity: u64,
    tiles: &BigintPortTiles,
    items: &[T],
    words_of: F,
) -> Result<(), BinaryJoltProverError>
where
    T: Sync,
    F: Fn(&T) -> Result<&[u64], BinaryJoltProverError> + Sync,
{
    let lane_shift = 6 + tiles.lane_bits();
    let stride = 1_usize.checked_shl(lane_shift).ok_or_else(shape)?;
    let expected_words = tiles.words();
    for (span, (start, log)) in ranges(capacity).enumerate() {
        let start_idx = start as usize;
        let end_idx = (start_idx + (1_usize << log)).min(items.len());
        if start_idx >= end_idx {
            continue;
        }
        let rect = *tiles.deltas().get(span).ok_or_else(shape)?;
        let span_items = items.get(start_idx..end_idx).ok_or_else(shape)?;
        write_rect_parallel(
            committed,
            rect,
            stride,
            span_items,
            |chunk, rows_slice, local| {
                write_delta_range(
                    rows_slice,
                    local,
                    lane_shift,
                    expected_words,
                    0..chunk.len(),
                    |idx| words_of(&chunk[idx]),
                )
            },
        )?;
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures use admitted placement inputs"
)]
mod tests;
