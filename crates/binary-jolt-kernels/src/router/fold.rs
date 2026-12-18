//! Complete source-selector folds, with support-sized scratch for small traces.

use super::shape::{table_len, BitEntry, RouterError, RouterShape, WordSource};
mod arena;
mod buckets;
mod layout;
mod readout;
use crate::packed::buckets::{BucketPlacement, ByteBuckets, DigitHistogram, NibbleBuckets};
use crate::packed::pool::ScratchPool;
use crate::packed::scatter::ScatterPlan;
use crate::par::CycleChunks;
use crate::round::eq::eq_table;
use crate::source::{CycleSource, RowDigits, ValidatedTrace};
use arena::{detect_fold_tail, tail_eq_weight, ArenaLayout, ArenaPool, CycleArena};
use buckets::{
    bucket_gathered_words, bucket_row_words, bucket_words, gather_plan, FastShape, RowWord, PERIOD,
};
use jolt_field::F128;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use readout::{readout_cycles, readout_rows, ReadoutShape};
use std::cmp::Reverse;

const ZERO: F128 = F128::from_raw(0);
const DIGIT_TILE_CYCLES: usize = 128;
const DIGIT_TILE_MIN_CYCLES: usize = 1 << 18;
// Every trace word of `SyntheticTrace`: the view's six plus two gate stand-ins.
// Distinct words past the eighth are read per cycle (`WordRead::Trace`).
const GATHERED_WORDS: usize = 8;

#[derive(Debug, Clone, Copy)]
enum WordRead {
    Gathered(usize),
    Trace(usize),
    Bytecode(usize),
    Zero,
}

#[derive(Debug, Clone)]
struct ShapeLayout {
    words: Vec<(usize, WordSource)>,
    row_words: Vec<(usize, RowWord)>,
    digits: Vec<(usize, usize)>,
    flags: Vec<usize>,
    selectors: usize,
    selector_slots: Option<Vec<Option<usize>>>,
    byte_values: Vec<usize>,
    byte_flags: Vec<bool>,
    bases: Vec<usize>,
    row_bases: Vec<usize>,
    totals: Option<usize>,
    meta_len: usize,
}

/// Bucket sizing and byte-bucket selection.
/// `new` checks one selector set per shape. Each set may be empty or contain
/// every selector. Word, digit and flag ranges have one owner here.
#[derive(Debug, Clone)]
pub struct FoldLayout {
    shapes: Vec<ShapeLayout>,
    entries: usize,
    row_entries: usize,
    readout_shapes: Vec<ReadoutShape>,
}

fn storage_add(total: &mut usize, added: usize) -> Result<(), RouterError> {
    *total = total
        .checked_add(added)
        .filter(|&n| n <= isize::MAX as usize / 16)
        .ok_or(RouterError::Dimension {
            variables: usize::BITS as usize,
        })?;
    Ok(())
}

const fn word_sets(selectors: usize, words: usize, bytes: usize) -> usize {
    words
        * (bytes * BucketPlacement::Byte.word_entries()
            + (selectors - bytes) * BucketPlacement::Nibble.word_entries())
}

/// Outputs of the complete fold. Tables follow each shape's occupied-slot order;
/// histogram order follows the requested column list, with one entry per digit.
#[derive(Debug)]
pub struct FoldOutput {
    pub folds: Vec<Vec<F128>>,
    pub ra_fold: Vec<F128>,
    pub histograms: Vec<Vec<F128>>,
}

#[derive(Clone, Copy)]
enum HistogramPlan {
    Digit { shape: usize },
    Flag { shape: usize },
    Row,
    Cycle,
}

/// Build every `Fold[s,h] = Σ_j eq(r_cycle,j) Source[s,j] Select[h,j]`,
/// `ra_fold` and the requested digit histograms. `ra_fold` is accumulated
/// through the caller's scatter plan from the split equality tables without
/// allocating a cycle-sized weight buffer.
/// `layout` must be made by `FoldLayout::new` for these shapes and this source;
/// this is checked against its read-out identity. The plan must refer to the
/// same immutable source: required of the caller, not checked, detected by the
/// verifier through the resulting claims. `route` is never read.
#[expect(
    clippy::expect_used,
    reason = "validated geometry, private scratch ownership and freshly sized scatter buffers cannot fail"
)]
pub fn fold_pass<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    shapes: &[RouterShape],
    r_cycle: &[F128],
    plan: &ScatterPlan<S>,
    layout: &FoldLayout,
    histogram_columns: &[usize],
) -> Result<FoldOutput, RouterError> {
    let source = trace.source().as_ref();
    let log_t = layout.validate(trace, shapes, r_cycle, plan)?;
    let compact_layout = plan
        .digit_snapshot()
        .map(|digits| layout.compact(trace, shapes, digits))
        .transpose()?;
    let layout = compact_layout.as_ref().unwrap_or(layout);
    let histograms = Histograms::new(source, layout, histogram_columns)?;
    let geometry = CycleChunks::new(log_t, 0).expect("validated cycles");
    let (low, high) = geometry.split_point(r_cycle).expect("checked cycle point");
    let low = eq_table(low, None);
    let high = eq_table(high, None);
    let fuse_rows = !layout.shapes.is_empty() && {
        let bc_rows = source.bytecode_rows();
        let workers = rayon::current_num_threads().max(1);
        bc_rows <= (1 << 20)
            && (bc_rows <= (1 << 15) || bc_rows.saturating_mul(workers) <= source.cycles() / 4)
    };
    let arena_layout = ArenaLayout::new(
        layout,
        histograms.cycle_entries,
        if fuse_rows { source.bytecode_rows() } else { 0 },
    );
    let pool = ArenaPool::new(&arena_layout);
    CyclePass {
        source,
        layout,
        arena_layout: &arena_layout,
        shapes,
        geometry,
        pool: &pool,
        histograms: &histograms,
        low: &low,
        high: &high,
        fuse_rows,
    }
    .run();
    let mut arena = pool.merge();
    let mut folds: Vec<_> = shapes
        .iter()
        .map(|shape| unsafe_allocate_zero_vec(shape.fold_len()))
        .collect();
    readout_cycles(layout, &arena_layout, &arena, &mut folds);
    let mut histogram_outputs = histograms.read_cycles(layout, &arena_layout, &mut arena);
    let ra_fold = if fuse_rows {
        std::mem::take(&mut arena.rows)
    } else {
        let low_bits = geometry.low_bits();
        let low_mask = low.len() - 1;
        let [ra_fold] = plan.scatter(|cycle| [high[cycle >> low_bits] * low[cycle & low_mask]]);
        ra_fold
    };
    drop(arena);
    drop(low);
    drop(high);
    let row_pool = ScratchPool::new(histograms.row_entries)?;
    RowPass {
        source,
        layout,
        shapes,
        pool: &row_pool,
        histograms: &histograms.rows,
        weights: &ra_fold,
    }
    .run(geometry.chunk_len())?;
    let row_buckets = row_pool.merge().expect("all row loans returned");
    readout_rows(layout, &row_buckets, &mut folds);
    histograms.read_rows(layout, &row_buckets, &mut histogram_outputs);
    Ok(FoldOutput {
        folds,
        ra_fold,
        histograms: histogram_outputs,
    })
}

struct Histograms<'a, S> {
    source: &'a S,
    columns: &'a [usize],
    plans: Vec<HistogramPlan>,
    offsets: Vec<usize>,
    fallbacks: Vec<Vec<(usize, usize)>>,
    direct: Vec<(usize, usize)>,
    rows: Vec<(usize, usize)>,
    cycle_entries: usize,
    row_entries: usize,
}

impl<'a, S: CycleSource> Histograms<'a, S> {
    fn new(
        source: &'a S,
        layout: &FoldLayout,
        histogram_columns: &'a [usize],
    ) -> Result<Self, RouterError> {
        let mut hist_plans = Vec::with_capacity(histogram_columns.len());
        let mut hist_offsets = Vec::with_capacity(histogram_columns.len());
        let mut scratch_len = layout.entries;
        for &column in histogram_columns {
            if column >= source.digit_columns() {
                return Err(RouterError::Column {
                    column,
                    columns: source.digit_columns(),
                });
            }
            let bound = table_len(source.bits(column))?;
            hist_offsets.push(scratch_len);
            storage_add(&mut scratch_len, bound)?;
            let marginal = layout.shapes.iter().enumerate().find_map(|(shape, s)| {
                if s.digits.iter().any(|&(c, _)| c == column) {
                    Some(HistogramPlan::Digit { shape })
                } else if s.flags.contains(&column) {
                    Some(HistogramPlan::Flag { shape })
                } else {
                    None
                }
            });
            hist_plans.push(if source.by_row(column) {
                HistogramPlan::Row
            } else {
                marginal.unwrap_or(HistogramPlan::Cycle)
            });
        }
        let mut fallbacks = vec![Vec::new(); layout.shapes.len()];
        let mut direct_histograms = Vec::new();
        let mut row_histograms = Vec::new();
        let mut row_hist_base = layout.row_entries;
        for ((&column, &hp), &base) in histogram_columns.iter().zip(&hist_plans).zip(&hist_offsets)
        {
            match hp {
                HistogramPlan::Digit { shape } | HistogramPlan::Flag { shape } => {
                    fallbacks[shape].push((column, base));
                }
                HistogramPlan::Cycle => direct_histograms.push((column, base)),
                HistogramPlan::Row => row_histograms.push((column, row_hist_base)),
            }
            row_hist_base += 1 << source.bits(column);
        }
        let mut row_entries = layout.row_entries;
        for &column in histogram_columns {
            storage_add(&mut row_entries, table_len(source.bits(column))?)?;
        }
        Ok(Self {
            source,
            columns: histogram_columns,
            plans: hist_plans,
            offsets: hist_offsets,
            fallbacks,
            direct: direct_histograms,
            rows: row_histograms,
            cycle_entries: scratch_len,
            row_entries,
        })
    }
    #[expect(
        clippy::expect_used,
        reason = "the plan names checked marginal storage"
    )]
    fn read_cycles(
        &self,
        layout: &FoldLayout,
        arena_layout: &ArenaLayout,
        arena: &mut CycleArena,
    ) -> Vec<Vec<F128>> {
        let mut histograms = Vec::with_capacity(self.columns.len());
        for ((&column, &hp), &base) in self.columns.iter().zip(&self.plans).zip(&self.offsets) {
            let bound = 1 << self.source.bits(column);
            let hist_base = base - arena_layout.layout_entries;
            match hp {
                HistogramPlan::Row => {}
                HistogramPlan::Digit { shape } => {
                    let sl = &layout.shapes[shape];
                    let (digit_off, _) = sl.digit_offset(column).expect("selected digit marginal");
                    for (_, h) in sl.selector_indices() {
                        let flat = arena_layout.flat_slot(shape, h);
                        let slot_len = arena_layout.slot_lens[flat];
                        let Some((slot, hist)) = arena.slot_and_hist_mut(flat, slot_len) else {
                            continue;
                        };
                        let words_len = sl.words.len()
                            * BucketPlacement::from_bytes(sl.bytes(h)).word_entries();
                        let offset = words_len + digit_off;
                        let hist_dst = &mut hist[hist_base..hist_base + bound];
                        for (dst, &src) in hist_dst.iter_mut().zip(&slot[offset..offset + bound]) {
                            *dst += src;
                        }
                    }
                }
                HistogramPlan::Flag { shape } => {
                    let sl = &layout.shapes[shape];
                    let (flag_off, bit) = sl.flag_offset(column).expect("selected flag marginal");
                    for (_, h) in sl.selector_indices() {
                        let flat = arena_layout.flat_slot(shape, h);
                        let slot_len = arena_layout.slot_lens[flat];
                        let Some((slot, hist)) = arena.slot_and_hist_mut(flat, slot_len) else {
                            continue;
                        };
                        let words_len = sl.words.len()
                            * BucketPlacement::from_bytes(sl.bytes(h)).word_entries();
                        let offset = words_len + flag_off;
                        let sum = NibbleBuckets::position_bit(
                            slot[offset..offset + NibbleBuckets::ENTRIES_PER_POSITION]
                                .try_into()
                                .expect("flag position"),
                            bit,
                        )
                        .expect("checked flag bit");
                        hist[hist_base] += sum;
                    }
                }
                HistogramPlan::Cycle => {}
            }
            histograms.push(arena.hist[hist_base..hist_base + bound].to_vec());
        }
        histograms
    }
    fn read_rows(&self, layout: &FoldLayout, row_buckets: &[F128], histograms: &mut [Vec<F128>]) {
        let mut row_base = layout.row_entries;
        for ((&column, &hp), histogram) in self.columns.iter().zip(&self.plans).zip(histograms) {
            let bound = 1 << self.source.bits(column);
            if matches!(hp, HistogramPlan::Row) {
                histogram.copy_from_slice(&row_buckets[row_base..row_base + bound]);
            }
            row_base += bound;
        }
    }
}

struct CyclePass<'a, S: CycleSource> {
    source: &'a S,
    layout: &'a FoldLayout,
    arena_layout: &'a ArenaLayout,
    shapes: &'a [RouterShape],
    geometry: CycleChunks,
    pool: &'a ArenaPool<'a>,
    histograms: &'a Histograms<'a, S>,
    low: &'a [F128],
    high: &'a [F128],
    fuse_rows: bool,
}

impl<S: CycleSource> CyclePass<'_, S> {
    fn run(self) {
        let compact = self
            .layout
            .shapes
            .iter()
            .any(|shape| shape.selector_slots.is_some());
        let bulk = !compact && self.source.cycles() >= DIGIT_TILE_MIN_CYCLES;
        match (bulk, compact, self.fuse_rows) {
            (false, true, true) => self.run_digits::<false, true, true>(),
            (false, true, false) => self.run_digits::<false, true, false>(),
            (true, false, true) => self.run_digits::<true, false, true>(),
            (true, false, false) => self.run_digits::<true, false, false>(),
            (_, _, true) => self.run_digits::<false, false, true>(),
            (_, _, false) => self.run_digits::<false, false, false>(),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::expect_used,
        reason = "per-cycle inner update over validated layout and arena slices"
    )]
    #[inline(always)]
    fn push_cycle<const COMPACT: bool>(
        source: &S,
        layout: &FoldLayout,
        arena_layout: &ArenaLayout,
        shapes: &[RouterShape],
        reads: &[Vec<WordRead>],
        histograms: &Histograms<'_, S>,
        tile_words: &[[u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS],
        offset: usize,
        cycle: usize,
        e: F128,
        digit: impl Fn(usize) -> Option<usize>,
        arena: &mut CycleArena,
    ) {
        let hist_origin = arena_layout.layout_entries;
        for (index, ((shape, sl), reads)) in
            shapes.iter().zip(&layout.shapes).zip(reads).enumerate()
        {
            if let Some(h) = shape.selector_with(&digit) {
                let Some(h) = sl.slot::<COMPACT>(h) else {
                    continue;
                };
                let flat = arena_layout.flat_slot(index, h);
                let sm = arena_layout.slot_meta[flat];
                let slot_len = sm.slot_len;
                let words_len = sm.words_len;
                let slot = arena.slot_mut(flat, slot_len);
                let storage = &mut slot[..words_len];
                if sm.is_bytes {
                    bucket_words::<true, S>(source, reads, tile_words, offset, cycle, storage, e);
                } else {
                    bucket_words::<false, S>(source, reads, tile_words, offset, cycle, storage, e);
                }
                let mut base = words_len;
                for &(column, bound) in &sl.digits {
                    if let Some(digit) = digit(column) {
                        let storage = &mut slot[base..base + bound];
                        if bound == NibbleBuckets::ENTRIES_PER_POSITION {
                            let mut buckets =
                                NibbleBuckets::new(storage).expect("one padded digit position");
                            buckets.positions_mut()[0]
                                [digit & (NibbleBuckets::ENTRIES_PER_POSITION - 1)] += e;
                        } else if let Some(last) = storage.len().checked_sub(1) {
                            storage[digit.min(last)] += e;
                        }
                    }
                    base += bound;
                }
                for flags in sl.flags.chunks(NibbleBuckets::BITS_PER_POSITION) {
                    let mut value = 0;
                    for (bit, &column) in flags.iter().enumerate() {
                        value |= usize::from(digit(column).is_some()) << bit;
                    }
                    let mut buckets = NibbleBuckets::new(
                        &mut slot[base..base + NibbleBuckets::ENTRIES_PER_POSITION],
                    )
                    .expect("one packed flag position");
                    buckets.positions_mut()[0]
                        [value & (NibbleBuckets::ENTRIES_PER_POSITION - 1)] += e;
                    base += NibbleBuckets::ENTRIES_PER_POSITION;
                }
                if sl.totals.is_some() || !sl.words.is_empty() {
                    slot[slot_len - 1] += e;
                }
            } else {
                for &(column, base) in &histograms.fallbacks[index] {
                    if let Some(digit) = digit(column) {
                        arena.hist[base - hist_origin + digit] += e;
                    }
                }
            }
        }
        for &(column, base) in &histograms.direct {
            if let Some(digit) = digit(column) {
                arena.hist[base - hist_origin + digit] += e;
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "per-cycle inner update over validated flat descriptors and bulk digits"
    )]
    #[inline(always)]
    fn push_cycle_bulk<const REPEAT: bool>(
        source: &S,
        arena_layout: &ArenaLayout,
        fast_shapes: &[FastShape],
        reads: &[Vec<WordRead>],
        histograms: &Histograms<'_, S>,
        tile_words: &[[u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS],
        offset: usize,
        cycle: usize,
        e: F128,
        row_digits: &[u16],
        weights: &[F128],
        arena: &mut CycleArena,
    ) {
        let hist_origin = arena_layout.layout_entries;
        for (index, (fs, reads)) in fast_shapes.iter().zip(reads).enumerate() {
            if let Some(h) = fs.selector(row_digits) {
                let flat = fs.slot_base + h;
                let sm = arena_layout.slot_meta[flat];
                let slot = arena.slot_mut(flat, sm.slot_len);
                let storage = &mut slot[..sm.words_len];
                if REPEAT {
                    buckets::bucket_repeated(
                        source,
                        reads,
                        tile_words,
                        offset,
                        cycle,
                        storage,
                        weights,
                        e,
                        sm.is_bytes,
                    );
                } else if let Some(gwords) = &fs.gathered_words {
                    if sm.is_bytes {
                        bucket_gathered_words::<true>(gwords, tile_words, offset, storage, e);
                    } else {
                        bucket_gathered_words::<false>(gwords, tile_words, offset, storage, e);
                    }
                } else if sm.is_bytes {
                    bucket_words::<true, S>(source, reads, tile_words, offset, cycle, storage, e);
                } else {
                    bucket_words::<false, S>(source, reads, tile_words, offset, cycle, storage, e);
                }
                if fs.has_meta {
                    let meta = &mut slot[sm.words_len..];
                    for &(column, base, max_idx, skip) in &fs.digits {
                        let d = row_digits[column];
                        if d > skip {
                            meta[base + (usize::from(d) - 1).min(max_idx)] += e;
                        }
                    }
                    for &(cols, len, base) in &fs.flags {
                        let mut value = 0_usize;
                        for (bit, &column) in cols[..len].iter().enumerate() {
                            value |= usize::from(row_digits[column] != 0) << bit;
                        }
                        if value != 0 {
                            meta[base + value] += e;
                        }
                    }
                }
                if fs.has_total {
                    slot[sm.slot_len - 1] += e;
                }
            } else {
                for &(column, base) in &histograms.fallbacks[index] {
                    let d = row_digits[column];
                    if d != 0 {
                        arena.hist[base - hist_origin + usize::from(d) - 1] += e;
                    }
                }
            }
        }
        for &(column, base) in &histograms.direct {
            let d = row_digits[column];
            if d != 0 {
                arena.hist[base - hist_origin + usize::from(d) - 1] += e;
            }
        }
    }

    fn run_digits<const BULK_DIGITS: bool, const COMPACT: bool, const FUSE_ROWS: bool>(self) {
        let Self {
            source,
            layout,
            arena_layout,
            shapes,
            geometry,
            pool,
            histograms,
            low,
            high,
            fuse_rows: _,
        } = self;
        if layout.shapes.is_empty() && histograms.direct.is_empty() {
            return;
        }
        let columns = layout
            .shapes
            .iter()
            .flat_map(|shape| {
                shape
                    .digits
                    .iter()
                    .map(|&(column, _)| column)
                    .chain(shape.flags.iter().copied())
            })
            .chain(
                shapes
                    .iter()
                    .flat_map(|shape| shape.factors().iter().map(|factor| factor.column)),
            )
            .chain(histograms.direct.iter().map(|&(column, _)| column))
            .max()
            .map_or(0, |column| column + 1);
        let (all_trace_words, gathered, reads) = gather_plan(&layout.shapes);
        let fast_shapes: Vec<FastShape> = shapes
            .iter()
            .zip(&layout.shapes)
            .zip(&reads)
            .enumerate()
            .map(|(idx, ((shape, sl), reads))| {
                FastShape::new(
                    arena_layout.shape_slot_bases[idx],
                    shape,
                    sl,
                    reads,
                    histograms.columns,
                )
            })
            .collect();
        let check_bytecode = FUSE_ROWS
            || reads
                .iter()
                .any(|r| r.iter().any(|w| matches!(w, WordRead::Bytecode(_))));
        let tail_start = detect_fold_tail(source, &all_trace_words, columns, check_bytecode);
        let cycles = geometry.len();
        let live_cycles = tail_start.min(cycles);
        let chunk_len = geometry.chunk_len();
        let live_chunks = live_cycles.div_ceil(chunk_len);
        let min_chunks = live_chunks
            .div_ceil(rayon::current_num_threads().saturating_mul(16))
            .max(1);
        (0..live_chunks)
            .into_par_iter()
            .with_min_len(min_chunks)
            .for_each_init(
                || {
                    if BULK_DIGITS {
                        vec![0_u16; DIGIT_TILE_CYCLES * columns]
                    } else {
                        Vec::new()
                    }
                },
                |digits, chunk| {
                    let interval_start = chunk * chunk_len;
                    let interval_end = (interval_start + chunk_len).min(live_cycles);
                    let mut arena = pool.take();
                    let mut tile_words = [[0_u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS];
                    let blocks = (interval_end - interval_start).div_ceil(low.len());
                    for block in 0..blocks {
                        let start = interval_start + block * low.len();
                        let block_len = (interval_end - start).min(low.len());
                        let hi = high[start / low.len()];
                        for (tile, lows) in low[..block_len].chunks(DIGIT_TILE_CYCLES).enumerate() {
                            let tile_start = start + tile * DIGIT_TILE_CYCLES;
                            for (column, &word) in tile_words.iter_mut().zip(&gathered) {
                                source.trace_word_block(
                                    word,
                                    tile_start,
                                    &mut column[..lows.len()],
                                );
                            }
                            if BULK_DIGITS {
                                source.digits_prefix(
                                    tile_start..tile_start + lows.len(),
                                    columns,
                                    &mut digits[..lows.len() * columns],
                                );
                            }
                            // A repeated digit tile shares selectors, metadata and marginals.
                            // Trace words and fetch indices may still vary independently.
                            if BULK_DIGITS
                                && lows.len() == DIGIT_TILE_CYCLES
                                && digits[PERIOD * columns..]
                                    == digits[..(DIGIT_TILE_CYCLES - PERIOD) * columns]
                            {
                                let mut weights = [ZERO; DIGIT_TILE_CYCLES];
                                let mut mass = [ZERO; PERIOD];
                                for (i, (&lo, w)) in lows.iter().zip(&mut weights).enumerate() {
                                    *w = hi * lo;
                                    mass[i % PERIOD] += *w;
                                    if FUSE_ROWS {
                                        arena.rows[source.bytecode_index(tile_start + i)] += *w;
                                    }
                                }
                                for (offset, e) in mass.into_iter().enumerate() {
                                    Self::push_cycle_bulk::<true>(
                                        source,
                                        arena_layout,
                                        &fast_shapes,
                                        &reads,
                                        histograms,
                                        &tile_words,
                                        offset,
                                        tile_start + offset,
                                        e,
                                        &digits[offset * columns..(offset + 1) * columns],
                                        &weights,
                                        &mut arena,
                                    );
                                }
                                continue;
                            }
                            for (offset, &lo) in lows.iter().enumerate() {
                                let cycle = tile_start + offset;
                                let e = hi * lo;
                                if FUSE_ROWS {
                                    arena.rows[source.bytecode_index(cycle)] += e;
                                }
                                if BULK_DIGITS && !COMPACT {
                                    let row_digits =
                                        &digits[offset * columns..(offset + 1) * columns];
                                    Self::push_cycle_bulk::<false>(
                                        source,
                                        arena_layout,
                                        &fast_shapes,
                                        &reads,
                                        histograms,
                                        &tile_words,
                                        offset,
                                        cycle,
                                        e,
                                        row_digits,
                                        &[],
                                        &mut arena,
                                    );
                                } else {
                                    let row_digits = if BULK_DIGITS {
                                        &digits[offset * columns..(offset + 1) * columns]
                                    } else {
                                        &[]
                                    };
                                    let digit = |column: usize| {
                                        if BULK_DIGITS {
                                            row_digits.get(column)?.checked_sub(1).map(usize::from)
                                        } else {
                                            source.digit(column, cycle)
                                        }
                                    };
                                    Self::push_cycle::<COMPACT>(
                                        source,
                                        layout,
                                        arena_layout,
                                        shapes,
                                        &reads,
                                        histograms,
                                        &tile_words,
                                        offset,
                                        cycle,
                                        e,
                                        digit,
                                        &mut arena,
                                    );
                                }
                            }
                        }
                    }
                },
            );
        if live_cycles < cycles {
            let tail_e = tail_eq_weight(low, high, live_cycles);
            if tail_e != ZERO {
                let last = cycles - 1;
                let mut arena = pool.take();
                if FUSE_ROWS {
                    arena.rows[source.bytecode_index(last)] += tail_e;
                }
                let mut tile_words = [[0_u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS];
                for (column, &word) in tile_words.iter_mut().zip(&gathered) {
                    column[0] = source.trace_word(word, last);
                }
                Self::push_cycle::<COMPACT>(
                    source,
                    layout,
                    arena_layout,
                    shapes,
                    &reads,
                    histograms,
                    &tile_words,
                    0,
                    last,
                    tail_e,
                    |column| source.digit(column, last),
                    &mut arena,
                );
            }
        }
    }
}

struct RowPass<'a, S> {
    source: &'a S,
    layout: &'a FoldLayout,
    shapes: &'a [RouterShape],
    pool: &'a ScratchPool,
    histograms: &'a [(usize, usize)],
    weights: &'a [F128],
}

impl<S: CycleSource> RowPass<'_, S> {
    fn run(self, chunk_len: usize) -> Result<(), RouterError> {
        if self
            .layout
            .shapes
            .iter()
            .any(|shape| shape.selector_slots.is_some())
        {
            self.run_layout::<true>(chunk_len)
        } else {
            self.run_layout::<false>(chunk_len)
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "row chunks hold exclusive scratch loans"
    )]
    fn run_layout<const COMPACT: bool>(self, chunk_len: usize) -> Result<(), RouterError> {
        let Self {
            source,
            layout,
            shapes,
            pool: row_pool,
            histograms,
            weights,
        } = self;
        let row_shapes: Vec<_> = shapes
            .iter()
            .zip(&layout.shapes)
            .filter(|(_, sl)| !sl.row_words.is_empty())
            .map(|(shape, sl)| (shape.row_selector(source), sl))
            .collect();
        let histograms: Vec<_> = histograms
            .iter()
            .map(|&(column, base)| (RowDigits::new(source, column), base))
            .collect();
        // The earliest offending chunk reports, and rows ascend within it.
        let fault = weights
            .par_chunks(chunk_len)
            .enumerate()
            .map(|(chunk, rows)| -> Result<(), RouterError> {
                let mut scratch = row_pool.take().expect("sequential row body");
                for (offset, &e) in rows.iter().enumerate() {
                    if e == ZERO {
                        continue;
                    }
                    let row = chunk * chunk_len + offset;
                    for &(selector, sl) in &row_shapes {
                        if let Some(h) = selector.read(source, row)? {
                            let Some(h) = sl.slot::<COMPACT>(h) else {
                                continue;
                            };
                            let bytes = sl.bytes(h);
                            let size = BucketPlacement::from_bytes(bytes).word_entries();
                            let base = sl.row_bases[h];
                            let storage = &mut scratch[base..base + sl.row_words.len() * size];
                            if bytes {
                                bucket_row_words::<true, S>(source, &sl.row_words, row, storage, e);
                            } else {
                                bucket_row_words::<false, S>(
                                    source,
                                    &sl.row_words,
                                    row,
                                    storage,
                                    e,
                                );
                            }
                        }
                    }
                    for &(reader, base) in &histograms {
                        if let Some(digit) = reader.read(source, row)? {
                            scratch[base + digit] += e;
                        }
                    }
                }
                Ok(())
            })
            .find_first(Result::is_err);
        fault.unwrap_or(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::buckets::bucket_word;
    use super::readout::{read_word, restore_row_basis, word_total};
    use super::{storage_add, BucketPlacement, RouterError, F128, ZERO};

    #[test]
    fn affine_word_buckets_preserve_bits_and_total() {
        let words = [
            0,
            1,
            0x0123_4567_89ab_cdef,
            1 << 63,
            u64::MAX,
            0xffff_ffff_8000_0000,
            0x8000_0000_0123_4567,
            0x8000_0000,
        ];
        for weights in [
            words.map(|word| F128::from_raw(u128::from(word) + 0x1234)),
            [F128::from_raw(0x55aa); 8],
            [ZERO; 8],
        ] {
            let total = weights
                .iter()
                .copied()
                .fold(ZERO, |sum, weight| sum + weight);
            let expected: [F128; 64] = std::array::from_fn(|bit| {
                words
                    .iter()
                    .zip(weights)
                    .filter(|(word, _)| (**word >> bit) & 1 != 0)
                    .fold(ZERO, |sum, (_, weight)| sum + weight)
            });
            for basis in [0, 0x8000_0000, 0xffff_ffff_8000_0000, u64::MAX] {
                for bytes in [false, true] {
                    let mut storage = vec![ZERO; BucketPlacement::from_bytes(bytes).word_entries()];
                    for (&word, weight) in words.iter().zip(weights) {
                        let word = word ^ basis;
                        if bytes {
                            bucket_word::<true, true>(&mut storage, word, weight);
                        } else {
                            bucket_word::<false, true>(&mut storage, word, weight);
                        }
                    }
                    let mut bits = [ZERO; 64];
                    read_word(&storage, 0, bytes, &mut bits);
                    restore_row_basis(&mut bits, basis, word_total(&storage, 0, bytes));
                    assert_eq!(bits, expected);
                    assert_eq!(word_total(&storage, 0, bytes), total);
                    // Equal weights cancel in characteristic two, including in the complement slot.
                    let weight = F128::from_raw(0x55aa);
                    for _ in 0..2 {
                        if bytes {
                            bucket_word::<true, true>(&mut storage, u64::MAX ^ basis, weight);
                        } else {
                            bucket_word::<false, true>(&mut storage, u64::MAX ^ basis, weight);
                        }
                    }
                    read_word(&storage, 0, bytes, &mut bits);
                    restore_row_basis(&mut bits, basis, word_total(&storage, 0, bytes));
                    assert_eq!(bits, expected);
                    assert_eq!(word_total(&storage, 0, bytes), total);
                }
            }
        }
    }

    // keep: (c) zero-skipping cycle buckets (TRACK_ZERO=false) match direct bit sums for byte and nibble placements
    #[test]
    fn zero_skipping_word_buckets_match_direct_bit_sums() {
        let words = [
            0_u64,
            1,
            0x80,
            0x0010_0000_0000_0000,
            0x0123_4567_89ab_cdef,
            u64::MAX,
            0xffff_ffff_ffff_fff8,
            0x0000_0000_0000_ff00,
        ];
        let weights = words.map(|w| F128::from_raw(u128::from(w.wrapping_mul(0x9e37)) + 7));
        let expected: [F128; 64] = std::array::from_fn(|bit| {
            words
                .iter()
                .zip(weights)
                .filter(|(w, _)| (**w >> bit) & 1 != 0)
                .fold(ZERO, |acc, (_, weight)| acc + weight)
        });
        for bytes in [false, true] {
            let mut storage = vec![ZERO; BucketPlacement::from_bytes(bytes).word_entries()];
            for (&word, weight) in words.iter().zip(weights) {
                if bytes {
                    bucket_word::<true, false>(&mut storage, word, weight);
                } else {
                    bucket_word::<false, false>(&mut storage, word, weight);
                }
            }
            let mut bits = [ZERO; 64];
            read_word(&storage, 0, bytes, &mut bits);
            assert_eq!(bits, expected, "bytes={bytes}");
        }
    }

    #[test]
    fn bucket_and_histogram_storage_reject_unrepresentable_bytes() {
        let error = RouterError::Dimension {
            variables: usize::BITS as usize,
        };
        let mut elements = usize::MAX;
        assert_eq!(storage_add(&mut elements, 1), Err(error.clone()));
        let mut elements = 0;
        assert_eq!(
            storage_add(&mut elements, 1 << (usize::BITS - 4)),
            Err(error)
        );
    }
}
