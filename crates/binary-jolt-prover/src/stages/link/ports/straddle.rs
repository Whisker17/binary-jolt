//! Straddle records in public tile order and their virtual input words.

use super::{port, Lanes, PortRecord};
use crate::{
    error::BinaryJoltProverError,
    family::scatter::{band_record_range, live_row_count, BandJob},
    plane::{CycleReader, DigitWord},
};
#[cfg(test)]
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::straddle::{Family, Pair};
use binary_jolt_arith::{Configuration, FamilyKind, Variant};
use binary_jolt_kernels::memory::ports::{RamPortError, RamPortId, RamPortWord};
use binary_jolt_verifier::stages::link::pointer::PointerLayout;
use binary_jolt_verifier::stages::reduce::ports::{
    delta_words, PointerSegments, PortError, WordSource,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};
#[cfg(test)]
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct RawStraddle {
    pair: u8,
    ordinal: usize,
    cycle: usize,
    ram_index: u64,
    rd_pre_value: u64,
    inc: u64,
    low: RamPortWord,
    high: Option<RamPortWord>,
    word_count: usize,
}

pub(crate) struct StraddleEvents {
    by_class: Box<[Vec<RawStraddle>; RecordType::STRADDLE_CLASSES]>,
}

impl Default for StraddleEvents {
    fn default() -> Self {
        Self {
            by_class: Box::new(std::array::from_fn(|_| Vec::new())),
        }
    }
}

impl StraddleEvents {
    pub(crate) fn scan<D: DigitWord>(
        reader: &CycleReader<'_, D>,
    ) -> Result<Self, BinaryJoltProverError> {
        const SCAN_CHUNK: usize = 4096;
        let _span = tracing::info_span!("mext.straddle.index").entered();
        let witness = reader.common();
        let configuration = witness.layout().configuration();
        let total = witness.ram_ports.record_count();
        if total == 0 {
            return Ok(Self::default());
        }
        let num_chunks = total.div_ceil(SCAN_CHUNK);
        let load_id = Family::StraddleLoad.ram_port_id();
        let store_id = Family::StraddleStore.ram_port_id();
        let parts = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| -> Result<_, BinaryJoltProverError> {
                let start = chunk_idx * SCAN_CHUNK;
                let end = (start + SCAN_CHUNK).min(total);
                let mut by_class: [Vec<RawStraddle>; RecordType::STRADDLE_CLASSES] =
                    std::array::from_fn(|_| Vec::new());
                let mut family_counts = [0_usize; 2];
                for index in start..end {
                    let Some((cycle, words)) = witness.ram_ports.record_at(index) else {
                        continue;
                    };
                    let Some(&first) = words.first() else {
                        continue;
                    };
                    let (slot, family) = if first.id.family == load_id {
                        (0, Family::StraddleLoad)
                    } else if first.id.family == store_id {
                        (1, Family::StraddleStore)
                    } else {
                        continue;
                    };
                    let (variant, pos, ram_index, rd_pre_value, inc) =
                        reader.straddle_cycle(cycle)?;
                    let class = straddle_class(variant, pos, configuration, family)?;
                    let class_idx = class.straddle_index().ok_or(RamPortError::Shape)?;
                    let (RecordType::StraddleLoad(pair) | RecordType::StraddleStore(pair)) = class
                    else {
                        return Err(RamPortError::Shape.into());
                    };
                    let ordinal = family_counts[slot];
                    family_counts[slot] = ordinal.checked_add(1).ok_or(RamPortError::Capacity)?;
                    let bucket = by_class.get_mut(class_idx).ok_or(RamPortError::Shape)?;
                    bucket.try_reserve(1).map_err(|_| RamPortError::Capacity)?;
                    bucket.push(RawStraddle {
                        pair,
                        ordinal,
                        cycle,
                        ram_index,
                        rd_pre_value,
                        inc,
                        low: first,
                        high: words.get(1).copied(),
                        word_count: words.len(),
                    });
                }
                Ok((by_class, family_counts))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut family_bases = Vec::with_capacity(parts.len());
        let mut running_family = [0_usize; 2];
        let mut counts = [0_u64; RecordType::STRADDLE_CLASSES];
        for (by_class, family_counts) in &parts {
            family_bases.push(running_family);
            for (running, &added) in running_family.iter_mut().zip(family_counts) {
                *running = running.checked_add(added).ok_or(RamPortError::Capacity)?;
            }
            for (dst, src) in counts.iter_mut().zip(by_class) {
                *dst = dst
                    .checked_add(src.len() as u64)
                    .ok_or(RamPortError::Capacity)?;
            }
        }

        let mut by_class: Box<[Vec<RawStraddle>; RecordType::STRADDLE_CLASSES]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        by_class
            .as_mut_slice()
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(class_idx, dest)| -> Result<(), BinaryJoltProverError> {
                let total_len =
                    usize::try_from(counts[class_idx]).map_err(|_| RamPortError::Capacity)?;
                if total_len == 0 {
                    return Ok(());
                }
                dest.try_reserve_exact(total_len)
                    .map_err(|_| RamPortError::Capacity)?;
                let slot = usize::from(class_idx >= RecordType::LOAD_CLASSES);
                for ((chunk_buckets, _), bases) in parts.iter().zip(&family_bases) {
                    let base = bases[slot];
                    for &raw in &chunk_buckets[class_idx] {
                        dest.push(RawStraddle {
                            ordinal: raw.ordinal + base,
                            ..raw
                        });
                    }
                }
                Ok(())
            })?;
        Ok(Self { by_class })
    }
}

pub(crate) fn straddle_counts(events: &StraddleEvents) -> [u64; RecordType::STRADDLE_CLASSES] {
    events.by_class.each_ref().map(|bucket| bucket.len() as u64)
}

fn straddle_class(
    variant: Variant,
    pos: u8,
    configuration: Configuration,
    family: Family,
) -> Result<RecordType, BinaryJoltProverError> {
    let kind = variant
        .line_for(configuration)
        .access
        .and_then(|access| access.kind)
        .ok_or(RamPortError::Shape)?;
    let pair = Pair {
        kind,
        offset: pos & 7,
    };
    RecordType::straddle(pair)
        .filter(|class| class.family().code() == family.kind())
        .ok_or_else(|| RamPortError::Shape.into())
}

/// The RAM stream numbers events in cycle order. A gather visits them in
/// public rank order and uses `ordinal` to push a read back to that stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StraddleRead {
    pub(crate) ordinal: usize,
    pub(crate) old: [u64; 2],
    /// Load result O or store source RdPre.
    pub(crate) source: u64,
}

type Placed = ([Arc<Vec<PortRecord>>; 2], [Arc<Vec<StraddleRead>>; 2]);

#[cfg(test)]
struct Placement {
    ranges: [Vec<Range<usize>>; RecordType::STRADDLE_CLASSES],
    slots: [Vec<Option<(PortRecord, StraddleRead)>>; 2],
}

#[cfg(test)]
impl Placement {
    fn new(entries: &RecordEntries) -> Result<Self, RamPortError> {
        let mut placement = Self {
            ranges: std::array::from_fn(|_| Vec::new()),
            slots: Default::default(),
        };
        let families = [FamilyKind::StraddleLoad, FamilyKind::StraddleStore];
        for (rows, family) in placement.slots.iter_mut().zip(families) {
            let table = entries
                .class_tiles(family)
                .map_err(|_| RamPortError::Shape)?;
            rows.resize_with(table.live() as usize, || None);
            for tile in table.tiles().iter().rev() {
                let ranges = tile
                    .class_id
                    .straddle_index()
                    .and_then(|i| placement.ranges.get_mut(i))
                    .ok_or(RamPortError::Shape)?;
                let start = tile.global_start as usize;
                ranges.push(start..start + (1 << tile.log_size));
            }
        }
        Ok(placement)
    }

    fn place(
        &mut self,
        slot: usize,
        class: RecordType,
        row: PortRecord,
        read: StraddleRead,
    ) -> Result<(), RamPortError> {
        let ranges = class
            .straddle_index()
            .and_then(|i| self.ranges.get_mut(i))
            .ok_or(RamPortError::Shape)?;
        let tile = ranges.last_mut().ok_or(RamPortError::Capacity)?;
        let rank = tile.next().ok_or(RamPortError::Capacity)?;
        if Range::is_empty(tile) {
            let _ = ranges.pop();
        }
        let target = self
            .slots
            .get_mut(slot)
            .and_then(|rows| rows.get_mut(rank))
            .ok_or(RamPortError::Shape)?;
        *target = Some((row, read));
        Ok(())
    }

    fn finish(self) -> Result<Placed, RamPortError> {
        let [load, store] = self.slots.map(|rows| {
            let mut records = Vec::with_capacity(rows.len());
            let mut reads = Vec::with_capacity(rows.len());
            for entry in rows {
                let (record, read) = entry.ok_or(RamPortError::Shape)?;
                records.push(record);
                reads.push(read);
            }
            Ok::<_, RamPortError>((records, reads))
        });
        let (loads, load_reads) = load?;
        let (stores, store_reads) = store?;
        Ok((
            [loads, stores].map(Arc::new),
            [load_reads, store_reads].map(Arc::new),
        ))
    }
}

fn build_straddle_entry(
    family: Family,
    raw: &RawStraddle,
) -> Result<(PortRecord, StraddleRead), BinaryJoltProverError> {
    if raw.word_count != 2 {
        return Err(RamPortError::Shape.into());
    }
    let low = raw.low;
    let Some(high) = raw.high else {
        return Err(RamPortError::Shape.into());
    };
    if low.id.record != raw.ordinal
        || low.id.port != 0
        || low.id.lane != 0
        || high.id != (RamPortId { lane: 1, ..low.id })
        || low.address.checked_add(1) != Some(high.address)
        || usize::try_from(raw.ram_index).ok() != Some(low.address)
    {
        return Err(RamPortError::Shape.into());
    }
    let (delta, source) = match (family, low.access.delta(), high.access.delta()) {
        (Family::StraddleLoad, None, None) => (None, raw.rd_pre_value ^ raw.inc),
        (Family::StraddleStore, Some(a), Some(b)) => (Some([a, b]), raw.rd_pre_value),
        _ => return Err(RamPortError::Shape.into()),
    };
    let old_low = low.access.old().ok_or(RamPortError::Old(low.id))?;
    let old_high = high.access.old().ok_or(RamPortError::Old(high.id))?;
    Ok((
        record(usize::from(raw.pair), raw.cycle, low.address, delta),
        StraddleRead {
            ordinal: raw.ordinal,
            old: [old_low, old_high],
            source,
        },
    ))
}

/// Reconstructs the two families' live prefixes from the replayed RAM events
/// and the fetched instruction. The port members supply the dead tail.
pub(crate) fn straddle_records(
    descriptor: &FamilyDescriptor,
    events: StraddleEvents,
) -> Result<Placed, BinaryJoltProverError> {
    const BUILD_CHUNK: usize = 1024;
    let _span = tracing::info_span!("mext.straddle.records").entered();
    let entries = descriptor
        .records()
        .map_err(|error| BinaryJoltProverError::Verifier(error.into()))?;
    let build_family = |family: Family,
                        kind: FamilyKind|
     -> Result<(Vec<PortRecord>, Vec<StraddleRead>), BinaryJoltProverError> {
        let table = entries.class_tiles(kind).map_err(|_| RamPortError::Shape)?;
        let live = table.live() as usize;
        let mut records = vec![
            PortRecord {
                flavour: None,
                cycle: 0,
                bases: Vec::new(),
                words: Vec::new(),
            };
            live
        ];
        let mut reads = vec![
            StraddleRead {
                ordinal: 0,
                old: [0; 2],
                source: 0,
            };
            live
        ];
        let mut class_cursor = [0_usize; RecordType::STRADDLE_CLASSES];
        let mut rec_rest = records.as_mut_slice();
        let mut read_rest = reads.as_mut_slice();
        let mut global_cursor = 0_usize;
        let mut tasks = Vec::new();
        for tile in table.tiles() {
            let class_idx = tile.class_id.straddle_index().ok_or(RamPortError::Shape)?;
            let start = tile.global_start as usize;
            let len = 1_usize << tile.log_size;
            if start != global_cursor || start + len > live {
                return Err(RamPortError::Shape.into());
            }
            let src_start = class_cursor[class_idx];
            let src_end = src_start.checked_add(len).ok_or(RamPortError::Capacity)?;
            if src_end > events.by_class[class_idx].len() {
                return Err(RamPortError::Shape.into());
            }
            class_cursor[class_idx] = src_end;
            global_cursor += len;
            let (mut tile_recs, next_recs) = rec_rest.split_at_mut(len);
            let (mut tile_reads, next_reads) = read_rest.split_at_mut(len);
            rec_rest = next_recs;
            read_rest = next_reads;
            let mut offset = 0_usize;
            while offset < len {
                let take = (len - offset).min(BUILD_CHUNK);
                let (rec_chunk, r_tail) = tile_recs.split_at_mut(take);
                let (read_chunk, rd_tail) = tile_reads.split_at_mut(take);
                tile_recs = r_tail;
                tile_reads = rd_tail;
                tasks.push((class_idx, src_start + offset, rec_chunk, read_chunk));
                offset += take;
            }
        }
        let range = match family {
            Family::StraddleLoad => 0..RecordType::LOAD_CLASSES,
            Family::StraddleStore => RecordType::LOAD_CLASSES..RecordType::STRADDLE_CLASSES,
        };
        for (&cursor, bucket) in class_cursor[range.clone()]
            .iter()
            .zip(&events.by_class[range])
        {
            if cursor != bucket.len() {
                return Err(RamPortError::Capacity.into());
            }
        }
        if global_cursor != live {
            return Err(RamPortError::Shape.into());
        }
        tasks.into_par_iter().try_for_each(
            |(class_idx, src_start, rec_chunk, read_chunk)| -> Result<(), BinaryJoltProverError> {
                let src = &events.by_class[class_idx][src_start..src_start + rec_chunk.len()];
                for ((raw, dst_rec), dst_read) in src
                    .iter()
                    .zip(rec_chunk.iter_mut())
                    .zip(read_chunk.iter_mut())
                {
                    let (row, read) = build_straddle_entry(family, raw)?;
                    *dst_rec = row;
                    *dst_read = read;
                }
                Ok(())
            },
        )?;
        Ok((records, reads))
    };
    let (load_res, store_res) = rayon::join(
        || build_family(Family::StraddleLoad, FamilyKind::StraddleLoad),
        || build_family(Family::StraddleStore, FamilyKind::StraddleStore),
    );
    let (loads, load_reads) = load_res?;
    let (stores, store_reads) = store_res?;
    Ok((
        [loads, stores].map(Arc::new),
        [load_reads, store_reads].map(Arc::new),
    ))
}

#[derive(Clone, Copy)]
struct ActivePointerChunk {
    shift: usize,
    mask: usize,
    digit_start: usize,
    digit_lo: usize,
    digit_hi: usize,
    local_base: usize,
}

struct PointerBlockPlan {
    segment: usize,
    width: usize,
    active: Vec<ActivePointerChunk>,
}

fn pointer_block_plans(
    layout: &PointerLayout,
    segments: &PointerSegments,
    shape: impl Fn() -> BinaryJoltProverError,
) -> Result<Vec<PointerBlockPlan>, BinaryJoltProverError> {
    let mut covered = Vec::with_capacity(segments.blocks.len());
    let mut plans = Vec::with_capacity(segments.blocks.len());
    let first_digit = layout.first_digit();
    let is_affine = layout.is_affine();
    for block in &segments.blocks {
        let first = segments
            .layout_column(layout, block.columns.start)
            .ok_or_else(&shape)?;
        let width = block.columns.len();
        if width == 0 {
            return Err(shape());
        }
        let end = first.checked_add(width).ok_or_else(&shape)?;
        covered.push(first..end);
        let mut active = Vec::new();
        for chunk in layout.chunks() {
            let chunk_start = chunk.columns.start;
            let chunk_end = chunk.columns.end;
            let ov_start = first.max(chunk_start);
            let ov_end = end.min(chunk_end);
            if ov_start < ov_end {
                let digit_start = ov_start - chunk_start + first_digit;
                let digit_hi = ov_end - chunk_start + first_digit;
                active.push(ActivePointerChunk {
                    shift: chunk.bits.start,
                    mask: (1_usize << chunk.bits.len()) - 1,
                    digit_start,
                    digit_lo: if is_affine {
                        digit_start.max(1)
                    } else {
                        digit_start
                    },
                    digit_hi,
                    local_base: ov_start - first,
                });
            }
        }
        plans.push(PointerBlockPlan {
            segment: block.segment,
            width,
            active,
        });
    }
    for chunk in layout.chunks() {
        for column in chunk.columns.clone() {
            if !covered.iter().any(|range| range.contains(&column)) {
                return Err(shape());
            }
        }
    }
    Ok(plans)
}

/// Enqueues validated row-band write jobs for every live straddle family.
/// Only the live prefix needs writes. Unused stores keep zero increments.
pub(crate) fn write_straddle_records<'a>(
    total_rows: usize,
    descriptor: &FamilyDescriptor,
    records: &'a [Arc<Vec<PortRecord>>; 2],
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    let shape = || -> BinaryJoltProverError {
        port(PortError::Geometry(
            "a straddle record outside its placement",
        ))
        .into()
    };
    let tables = descriptor.straddle_tables();
    let geometries = Arc::new(
        descriptor
            .straddle_geometries(descriptor.layout())
            .map_err(|error| BinaryJoltProverError::Verifier(error.into()))?,
    );
    for geom_idx in 0..geometries.len() {
        let geometry = &geometries[geom_idx];
        let family = &geometry.family;
        let segments = &family.segments;
        let kind = family.lowering.straddle_family().ok_or_else(shape)?;
        let slot = Family::ALL
            .iter()
            .position(|other| *other == kind)
            .ok_or_else(shape)?;
        let family_records = records.get(slot).ok_or_else(shape)?;
        let table = tables.get(slot).copied().flatten().ok_or_else(shape)?;
        if family_records.len() > table.ranks() as usize {
            return Err(RamPortError::Capacity.into());
        }
        let [base_layout] = family.bases.as_slice() else {
            return Err(shape());
        };
        let [base_segments] = segments.bases.as_slice() else {
            return Err(shape());
        };
        for (_, tile) in &segments.words {
            if tile.lane_bits != 1 {
                return Err(shape());
            }
        }
        let cycle_blocks = pointer_block_plans(&family.cycle, &segments.cycle, shape)?;
        let base_blocks = pointer_block_plans(base_layout, base_segments, shape)?;
        family_records.par_iter().try_for_each(|record| {
            if segments.words.len() != record.words.len() || record.bases.len() != 1 {
                return Err(shape());
            }
            for ((source, _), (key, words)) in segments.words.iter().zip(&record.words) {
                if source != key || words.len() != 2 {
                    return Err(shape());
                }
            }
            Ok(())
        })?;
        // Each segment repeats the same rank spans in descending size order.
        let pieces = table.piece_count(1);
        let mut offset = 0_usize;
        for (span, (_, log)) in table.rank_spans().enumerate() {
            if offset >= family_records.len() {
                break;
            }
            let span_cap = 1_usize.checked_shl(log).ok_or_else(shape)?;
            let end = family_records.len().min(offset.saturating_add(span_cap));
            let span_records = &family_records[offset..end];
            offset = end;
            let rectangle = |segment: usize| {
                segment
                    .checked_mul(pieces)
                    .and_then(|first| first.checked_add(span))
                    .and_then(|index| geometry.rects.get(index))
                    .copied()
                    .ok_or_else(shape)
            };
            for (word_idx, (_, tile)) in segments.words.iter().enumerate() {
                let rect = rectangle(tile.segment)?;
                if rect.log_columns > 8 {
                    return Err(shape());
                }
                let col_bits = rect.log_columns as usize;
                let col_mask = (1_usize << col_bits) - 1;
                let rows_per_record = 1_usize << 7_u32.saturating_sub(rect.log_columns);
                let live_rows =
                    live_row_count(rect.log_columns, 7, span_records.len()).ok_or_else(shape)?;
                let job = BandJob::new_live(
                    total_rows,
                    rect,
                    rows_per_record,
                    live_rows,
                    move |rows_slice, first_row| {
                        let range = band_record_range(
                            rect.log_columns,
                            7,
                            first_row,
                            rows_slice.len(),
                            span_records.len(),
                        );
                        if range.is_empty() {
                            return Ok(());
                        }
                        for (j, record) in span_records[range].iter().enumerate() {
                            let words = &record.words[word_idx].1;
                            let base_off = j * 128;
                            for (lane, &word) in words.iter().enumerate() {
                                if word == 0 {
                                    continue;
                                }
                                let off = base_off + lane * 64;
                                if rect.log_columns >= 6 && rect.column.is_multiple_of(64) {
                                    let col = rect.column + (off & col_mask);
                                    let target = rows_slice
                                        .get_mut(off >> col_bits)
                                        .and_then(|row| row.get_mut(col / 64))
                                        .ok_or_else(shape)?;
                                    *target |= word;
                                } else {
                                    let mut w = word;
                                    while w != 0 {
                                        let bit = w.trailing_zeros() as usize;
                                        w &= w - 1;
                                        let x = off + bit;
                                        let col = rect.column + (x & col_mask);
                                        let target = rows_slice
                                            .get_mut(x >> col_bits)
                                            .and_then(|row| row.get_mut(col / 64))
                                            .ok_or_else(shape)?;
                                        *target |= 1_u64 << (col % 64);
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )
                .ok_or_else(shape)?;
                jobs.push(job);
            }
            for (is_cycle, pointer_bits, blocks) in [
                (true, family.cycle.bits(), &cycle_blocks),
                (false, base_layout.bits(), &base_blocks),
            ] {
                let pointer_limit = 1_usize
                    .checked_shl(pointer_bits as u32)
                    .unwrap_or(usize::MAX);
                for (block_idx, block) in blocks.iter().enumerate() {
                    let rect = rectangle(block.segment)?;
                    if rect.log_columns > 8 || block.width == 0 || !block.width.is_power_of_two() {
                        return Err(shape());
                    }
                    let width = block.width;
                    let log_width = width.ilog2();
                    let col_bits = rect.log_columns as usize;
                    let col_mask = (1_usize << col_bits) - 1;
                    let rows_per_record = 1_usize << log_width.saturating_sub(rect.log_columns);
                    let live_rows = live_row_count(rect.log_columns, log_width, span_records.len())
                        .ok_or_else(shape)?;
                    let check_bounds = block_idx == 0;
                    let active = block.active.clone();
                    let geometries = Arc::clone(&geometries);
                    let job = BandJob::new_live(
                        total_rows,
                        rect,
                        rows_per_record,
                        live_rows,
                        move |rows_slice, first_row| {
                            let range = band_record_range(
                                rect.log_columns,
                                log_width,
                                first_row,
                                rows_slice.len(),
                                span_records.len(),
                            );
                            if range.is_empty() {
                                return Ok(());
                            }
                            for (j, record) in span_records[range].iter().enumerate() {
                                let val = if is_cycle {
                                    record.cycle
                                } else {
                                    record.bases[0]
                                };
                                if check_bounds && val >= pointer_limit {
                                    let layout = if is_cycle {
                                        &geometries[geom_idx].family.cycle
                                    } else {
                                        &geometries[geom_idx].family.bases[0]
                                    };
                                    let _ = layout
                                        .encoded_columns(val)
                                        .map_err(|error| port(error.into()))?;
                                }
                                let base_off = j * width;
                                for chunk in &active {
                                    let digit = (val >> chunk.shift) & chunk.mask;
                                    if (chunk.digit_lo..chunk.digit_hi).contains(&digit) {
                                        let local = chunk.local_base + (digit - chunk.digit_start);
                                        let x = base_off + local;
                                        let col = rect.column + (x & col_mask);
                                        let target = rows_slice
                                            .get_mut(x >> col_bits)
                                            .and_then(|row| row.get_mut(col / 64))
                                            .ok_or_else(shape)?;
                                        *target |= 1_u64 << (col % 64);
                                    }
                                }
                            }
                            Ok(())
                        },
                    )
                    .ok_or_else(shape)?;
                    jobs.push(job);
                }
            }
        }
    }
    Ok(())
}

/// The record of pair `pair` of `family` at cycle `cycle` and word index
/// `base`, over the old words `old` and the store's source word `source`.
pub fn straddle_record(
    family: Family,
    pair: usize,
    cycle: usize,
    base: usize,
    old: [u64; 2],
    source: u64,
) -> PortRecord {
    let delta = match family {
        Family::StraddleLoad => None,
        Family::StraddleStore => family
            .pairs()
            .get(pair)
            .map(|&kind| delta_words(kind, old, source)),
    };
    record(pair, cycle, base, delta)
}

fn record(pair: usize, cycle: usize, base: usize, delta: Option<[u64; 2]>) -> PortRecord {
    PortRecord {
        flavour: Some(pair),
        cycle,
        bases: vec![base],
        words: delta.map_or_else(Vec::new, |words| {
            vec![(WordSource::Delta(0), Lanes::from(words))]
        }),
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use binary_jolt_arith::family::capacity::RecordEntry;
    use std::error::Error;

    // keep: (c) one or all classes use the same storage and evaluate only the selected store
    #[test]
    fn straddle_storage_depends_only_on_live_rows() -> Result<(), Box<dyn Error>> {
        for family in Family::ALL {
            let (slot, ty): (usize, fn(u8) -> RecordType) = match family {
                Family::StraddleLoad => (0, RecordType::StraddleLoad),
                Family::StraddleStore => (1, RecordType::StraddleStore),
            };
            let classes = family.pairs().len();
            let count = 3 * classes;
            for active in [1, classes] {
                let live = (count / active) as u32;
                let entries = RecordEntries::new(
                    (0..active)
                        .map(|h| RecordEntry::new(ty(h as u8), live, Some(live)))
                        .collect::<Result<Vec<_>, _>>()?,
                )?;
                let mut placement = Placement::new(&entries)?;
                for ordinal in 0..count {
                    let pair = active - 1 - ordinal % active;
                    let read = StraddleRead {
                        ordinal,
                        old: [0; 2],
                        source: u64::MAX,
                    };
                    let row = straddle_record(family, pair, ordinal, 1, read.old, read.source);
                    placement.place(slot, ty(pair as u8), row, read)?;
                }
                let (records, reads) = placement.finish()?;
                let rows = records.get(slot).ok_or(RamPortError::Shape)?;
                let table = entries.class_tiles(ty(0).family())?;
                let expected = table
                    .tiles()
                    .iter()
                    .flat_map(|tile| std::iter::repeat_n(tile.class_id, 1 << tile.log_size));
                assert_eq!(rows.len(), count);
                assert!(rows
                    .iter()
                    .filter_map(|row| row.flavour.map(|h| ty(h as u8)))
                    .eq(expected));
                let words = usize::from(family == Family::StraddleStore);
                for (row, read) in rows
                    .iter()
                    .zip(reads.get(slot).ok_or(RamPortError::Shape)?.iter())
                {
                    assert_eq!(row.cycle, read.ordinal);
                    assert_eq!(row.words.len(), words);
                    assert_eq!(row.words.capacity(), words);
                }
            }
        }
        Ok(())
    }

    // keep: (e) unused capacity and omitted classes supply no public ranks
    #[test]
    fn straddle_event_needs_a_live_class_tile() -> Result<(), Box<dyn Error>> {
        let declared = RecordType::StraddleStore(1);
        let entries = RecordEntries::new([RecordEntry::new(declared, 4, Some(0))?])?;
        let mut placement = Placement::new(&entries)?;
        for class in [declared, RecordType::StraddleStore(2)] {
            let read = StraddleRead {
                ordinal: 0,
                old: [0; 2],
                source: 1,
            };
            assert!(placement
                .place(1, class, record(1, 0, 1, Some([0; 2])), read)
                .is_err());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use super::{RecordType, WordSource};
    use crate::{
        backend::BinaryJoltBackend,
        continuation::capacity::{CapacityPolicy, CapacityProfile},
        prover::{prove, WitnessAdmission},
        witness_fixtures::{asm, binary_fixture},
    };
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_verifier::{
        admission::Admission,
        program::ProgramMode,
        proof::inspect,
        verifier::{verify, ByteAdmission, Single, VerifyRequest},
        whir::WhirBits,
    };
    use std::error::Error;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (c) parallel reconstruction preserves both live prefixes across interleaved accesses
    #[test]
    fn interleaved_straddles_keep_family_rank() -> Result<(), Box<dyn Error>> {
        let config = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
        let mode = ProgramMode::Public;
        let words = [
            asm::auipc(5, 1),
            asm::addi(6, 0, 1025),
            asm::sh(5, 6, 7),
            asm::lh(10, 5, 7),
            asm::addi(6, 6, -1),
            asm::bne(6, 0, -12),
            asm::jolt_success(),
        ];
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let prepared = binary_fixture::prepare_elf_with_scheme::<WhirBits>(
            &elf,
            config,
            mode,
            &[],
            (),
            &Admission::fixture::<WhirBits>(config, mode),
        );
        let (_, admitted) = WitnessAdmission::new(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )?;
        let (family, _) = admitted.family_for_test().ok_or("missing straddles")?;
        let [loads, stores] = &family.straddles;
        let [load_reads, store_reads] = &family.straddle_reads;
        assert_eq!((loads.len(), stores.len()), (1025, 1025));
        assert_eq!((load_reads.len(), store_reads.len()), (1025, 1025));
        assert!(stores.iter().is_sorted_by(|a, b| a.cycle < b.cycle));
        for (value, ((store, store_read), (load, load_read))) in (1_u64..=1025).rev().zip(
            stores
                .iter()
                .zip(store_reads.iter())
                .zip(loads.iter().zip(load_reads.iter())),
        ) {
            assert_eq!(store.cycle + 1, load.cycle);
            assert_eq!(store.bases, load.bases);
            assert_eq!(load.words, []);
            assert_eq!(store.words.len(), 1);
            assert_eq!(store.words[0].0, WordSource::Delta(0));
            assert_eq!(store_read.source, value);
            assert_eq!(load_read.old, [value << 56, value >> 8]);
        }
        Ok(())
    }

    // keep: (b) Rank 2 starts the second rectangle of every load and store segment.
    #[test]
    fn straddle_round_trip_with_live_and_empty_tail_spans() -> Result<(), Box<dyn Error>> {
        let config = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
        let mode = ProgramMode::Public;
        let admission = Admission::fixture::<WhirBits>(config, mode);
        let kinds = [RecordType::StraddleLoad(0), RecordType::StraddleStore(0)];
        for live in [3, 1] {
            let mut words = vec![asm::auipc(5, 1), asm::addi(6, 0, -1)];
            for _ in 0..live {
                words.extend([asm::sh(5, 6, 7), asm::lh(10, 5, 7)]);
            }
            words.resize(8, asm::addi(0, 0, 0)); // Both reservations must fit even with one live pair.
            words.push(asm::jolt_success());
            let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
            let prepared = binary_fixture::prepare_elf_with_scheme::<WhirBits>(
                &elf,
                config,
                mode,
                &[],
                (),
                &admission,
            );
            let profile = CapacityProfile::from_capacities(kinds.map(|ty| (ty, 3)))?;
            let witness = prepared
                .witness
                .with_capacity_policy(CapacityPolicy::Profile(profile));
            let pp = &prepared.preprocessing;
            let statement = &prepared.statement;
            let proof = prove(pp, statement, &witness, &BinaryJoltBackend::optimized())?;
            let header = inspect(&proof, pp.verifier(), statement)?;
            for kind in kinds {
                assert_eq!(header.records().get(kind).map(|e| e.capacity()), Some(3));
            }
            verify(VerifyRequest::bytes(
                pp.verifier(),
                statement,
                &proof,
                ByteAdmission::Integer,
                Single::default(),
            ))?;
        }
        Ok(())
    }
}
