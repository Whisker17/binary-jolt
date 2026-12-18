//! The walk's digit source: the bytecode, RAM and Pos groups read in place.

use crate::chunk_mirror::materialize::{
    eval_pair_packed, eval_single_packed, ColumnTable, GroupedBranchTables, RowMajorSource,
};
use crate::round::bind_pair;
use crate::source::PresentGroup;
use binary_jolt_arith::DigitZero;
use jolt_field::{JoltField, F128};
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, GatherRow};
use rayon::prelude::*;

const ZERO: F128 = F128::from_raw(0);
const ROW_MAJOR_MIN_CHUNK: usize = 256;

struct Column {
    group: usize,
    offset: usize,
    width: usize,
    mirror: Option<usize>,
}

/// Interleaved `(direct, flip)` lookup table for paired-gather rounds and
/// row-major materialization: one cache line per `(lo, hi)` digit pair.
pub(super) enum ChunkPairTable {
    PairedPow2 {
        flip: usize,
        bits: u32,
        pair_stride: usize,
        entries: Vec<[F128; 2]>,
    },
    DirectPair {
        flip: usize,
        stride: usize,
        entries: Vec<[F128; 2]>,
    },
    Single {
        chunk: usize,
        flip: Option<usize>,
    },
}

fn build_chunk_pairs(digits: &ChunkDigits, columns: &[ColumnTable]) -> Vec<ChunkPairTable> {
    let polys = columns.len();
    let mut pairs = Vec::with_capacity(digits.chunks.len());
    for chunk in 0..digits.chunks.len() {
        if chunk >= polys {
            break;
        }
        let flip = digits.flip(chunk, polys);
        let entry = match flip {
            Some(f) => match (&columns[chunk], &columns[f]) {
                (
                    ColumnTable::PairedPow2 {
                        bits,
                        pair_stride,
                        entries: a,
                    },
                    ColumnTable::PairedPow2 { entries: b, .. },
                ) => ChunkPairTable::PairedPow2 {
                    flip: f,
                    bits: *bits,
                    pair_stride: *pair_stride,
                    entries: a.iter().zip(b).map(|(&x, &y)| [x, y]).collect(),
                },
                (
                    ColumnTable::Direct { stride, entries: a },
                    ColumnTable::Direct { entries: b, .. },
                ) => ChunkPairTable::DirectPair {
                    flip: f,
                    stride: *stride,
                    entries: a.iter().zip(b).map(|(&x, &y)| [x, y]).collect(),
                },
                _ => ChunkPairTable::Single { chunk, flip },
            },
            None => ChunkPairTable::Single { chunk, flip: None },
        };
        pairs.push(entry);
    }
    pairs
}

pub(super) struct ChunkGroupedTables {
    branches: usize,
    columns: Vec<ColumnTable>,
    pairs: Vec<ChunkPairTable>,
}

impl ChunkGroupedTables {
    pub(super) fn from_grouped(digits: &ChunkDigits, grouped: GroupedBranchTables) -> Self {
        let branches = grouped.branches();
        let columns = grouped.into_columns();
        let pairs = build_chunk_pairs(digits, &columns);
        Self {
            branches,
            columns,
            pairs,
        }
    }
}

/// Direct columns in group order, followed by the certified complements.
pub(super) struct ChunkDigits {
    groups: Vec<PresentGroup>,
    chunks: Vec<Column>,
    pub(super) certified: Vec<usize>,
    cycles: usize,
    prefix_cycles: usize,
}

impl ChunkDigits {
    /// Finds the union's constant suffix: the pair holding the last cycle at
    /// which any group's digits differ from its final cycle's starts it.
    pub(super) fn new(groups: Vec<PresentGroup>, cycles: usize) -> Self {
        let mut chunks = Vec::new();
        let mut certified = Vec::new();
        for (index, group) in groups.iter().enumerate() {
            for (column, &width) in group.widths().iter().enumerate() {
                let mirror = DigitZero::Affine.needs_mirror(width as u8).then(|| {
                    certified.push(chunks.len());
                    certified.len() - 1
                });
                chunks.push(Column {
                    group: index,
                    offset: column,
                    width,
                    mirror,
                });
            }
        }
        let mut last_diff: Option<usize> = None;
        if cycles > 0 {
            for group in &groups {
                let columns = group.widths().len();
                if columns == 0 {
                    continue;
                }
                let start = last_diff.map_or(0, |cycle| cycle + 1);
                if start >= cycles {
                    break;
                }
                let bytes = &group.bytes()[..cycles * columns];
                let tail = &bytes[(cycles - 1) * columns..];
                if let Some(cycle) = find_last_diff(bytes, tail, start, cycles) {
                    last_diff = Some(last_diff.map_or(cycle, |prev| prev.max(cycle)));
                }
            }
        }
        let prefix_cycles = last_diff.map_or(0, |cycle| (cycle + 1).next_multiple_of(2));
        Self {
            groups,
            chunks,
            certified,
            cycles,
            prefix_cycles,
        }
    }

    #[inline]
    pub(super) fn group_count(&self) -> usize {
        self.groups.len()
    }

    #[inline]
    pub(super) fn group_bytes(&self, group: usize) -> (&[u8], usize) {
        let g = &self.groups[group];
        (g.bytes(), g.widths().len())
    }

    #[inline]
    pub(super) fn chunk_mirror(&self, chunk: usize) -> Option<(usize, usize)> {
        let c = &self.chunks[chunk];
        c.mirror.map(|k| (k, c.width))
    }

    /// Each chunk's digit at the final cycle, which the constant suffix repeats.
    pub(super) fn tail(&self) -> Vec<usize> {
        self.groups
            .iter()
            .flat_map(|group| {
                row(group, self.cycles - 1)
                    .iter()
                    .map(|&digit| usize::from(digit))
            })
            .collect()
    }

    /// The first round's row `row`: the base-table pair of each of the first
    /// `read` chunks into `out[c]`, from the column tables `tables` before any
    /// bind, and the sum of certified chunks' first-round pair-table entries.
    #[inline]
    pub(super) fn first_row(
        &self,
        row: usize,
        read: usize,
        tables: &[Vec<F128>],
        pairs: &[Vec<F128>],
        out: &mut [(F128, F128)],
    ) -> F128 {
        let mut leading = ZERO;
        let mut chunk = 0;
        for group in &self.groups {
            let columns = group.widths().len();
            let bytes = &group.bytes()[2 * row * columns..(2 * row + 2) * columns];
            let (lo, hi) = bytes.split_at(columns);
            for (&lo, &hi) in lo.iter().zip(hi) {
                let (lo, hi) = (usize::from(lo), usize::from(hi));
                if lo == hi {
                    if chunk < read {
                        let v = tables[chunk][lo];
                        out[chunk] = (v, v);
                    }
                } else {
                    if chunk < read {
                        let table = &tables[chunk];
                        out[chunk] = (table[lo], table[hi]);
                    }
                    if let Some(k) = self.chunks[chunk].mirror {
                        leading += pairs[k][(lo << self.chunks[chunk].width) | hi];
                    }
                }
                chunk += 1;
            }
        }
        leading
    }

    /// Gathers a tile of rows `(row_start..row_start + tile.len())`, hoisting
    /// group, column, and table dispatch out of the row loop.
    #[inline]
    pub(super) fn gather_grouped_tile<const MAX_COLS: usize>(
        &self,
        grouped: &ChunkGroupedTables,
        row_start: usize,
        polys: usize,
        tile: &mut [[(F128, F128); MAX_COLS]],
    ) {
        let branches = grouped.branches;
        match branches {
            2 => self.gather_grouped_tile_at::<2, MAX_COLS>(grouped, row_start, polys, tile),
            4 => self.gather_grouped_tile_at::<4, MAX_COLS>(grouped, row_start, polys, tile),
            8 => self.gather_grouped_tile_at::<8, MAX_COLS>(grouped, row_start, polys, tile),
            _ => {
                for (offset, values) in tile.iter_mut().enumerate() {
                    self.gather_grouped_pairs_dyn(
                        &grouped.columns,
                        branches,
                        row_start + offset,
                        &mut values[..polys],
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn gather_grouped_tile_at<const BRANCHES: usize, const MAX_COLS: usize>(
        &self,
        grouped: &ChunkGroupedTables,
        row_start: usize,
        polys: usize,
        tile: &mut [[(F128, F128); MAX_COLS]],
    ) {
        let polys = grouped.columns.len().min(polys);
        let len = tile.len();
        let mut chunk = 0;
        for group in &self.groups {
            let columns = group.widths().len();
            let side = BRANCHES * columns;
            let row_stride = 2 * side;
            let base = &group.bytes()[row_start * row_stride..(row_start + len) * row_stride];
            for offset in 0..columns {
                if chunk >= polys {
                    return;
                }
                match &grouped.pairs[chunk] {
                    ChunkPairTable::PairedPow2 {
                        flip,
                        bits,
                        pair_stride,
                        entries,
                    } => {
                        let (flip, bits, pair_stride) = (*flip, *bits, *pair_stride);
                        for (r, out) in tile.iter_mut().enumerate() {
                            let row_bytes = &base[r * row_stride..];
                            let (lo_b, hi_b) = row_bytes.split_at(side);
                            let (a_lo, b_lo) = if BRANCHES == 2 {
                                let d0 = usize::from(lo_b[offset]);
                                let d1 = usize::from(lo_b[columns + offset]);
                                let [a, b] = entries[(d0 << bits) | d1];
                                (a, b)
                            } else {
                                let (mut a, mut b) = (ZERO, ZERO);
                                for pair in 0..BRANCHES / 2 {
                                    let d0 = usize::from(lo_b[(2 * pair) * columns + offset]);
                                    let d1 = usize::from(lo_b[(2 * pair + 1) * columns + offset]);
                                    let [av, bv] =
                                        entries[pair * pair_stride + ((d0 << bits) | d1)];
                                    a += av;
                                    b += bv;
                                }
                                (a, b)
                            };
                            let (a_hi, b_hi) = if BRANCHES == 2 {
                                let d0 = usize::from(hi_b[offset]);
                                let d1 = usize::from(hi_b[columns + offset]);
                                let [a, b] = entries[(d0 << bits) | d1];
                                (a, b)
                            } else {
                                let (mut a, mut b) = (ZERO, ZERO);
                                for pair in 0..BRANCHES / 2 {
                                    let d0 = usize::from(hi_b[(2 * pair) * columns + offset]);
                                    let d1 = usize::from(hi_b[(2 * pair + 1) * columns + offset]);
                                    let [av, bv] =
                                        entries[pair * pair_stride + ((d0 << bits) | d1)];
                                    a += av;
                                    b += bv;
                                }
                                (a, b)
                            };
                            out[chunk] = (a_lo, a_hi);
                            out[flip] = (b_lo, b_hi);
                        }
                    }
                    ChunkPairTable::DirectPair {
                        flip,
                        stride,
                        entries,
                    } => {
                        let (flip, stride) = (*flip, *stride);
                        for (r, out) in tile.iter_mut().enumerate() {
                            let row_bytes = &base[r * row_stride..];
                            let (lo_b, hi_b) = row_bytes.split_at(side);
                            let (mut a_lo, mut b_lo) = (ZERO, ZERO);
                            let (mut a_hi, mut b_hi) = (ZERO, ZERO);
                            for branch in 0..BRANCHES {
                                let dl = usize::from(lo_b[branch * columns + offset]);
                                let [al, bl] = entries[branch * stride + dl];
                                a_lo += al;
                                b_lo += bl;
                                let dh = usize::from(hi_b[branch * columns + offset]);
                                let [ah, bh] = entries[branch * stride + dh];
                                a_hi += ah;
                                b_hi += bh;
                            }
                            out[chunk] = (a_lo, a_hi);
                            out[flip] = (b_lo, b_hi);
                        }
                    }
                    ChunkPairTable::Single { chunk: c, flip } => {
                        let main = &grouped.columns[*c];
                        let flip_table = flip.map(|f| &grouped.columns[f]);
                        for (r, out) in tile.iter_mut().enumerate() {
                            let row_bytes = &base[r * row_stride..];
                            let (lo_b, hi_b) = row_bytes.split_at(side);
                            let (a_lo, b_lo) = eval_pair_packed::<BRANCHES>(
                                main, flip_table, lo_b, columns, offset,
                            );
                            let (a_hi, b_hi) = eval_pair_packed::<BRANCHES>(
                                main, flip_table, hi_b, columns, offset,
                            );
                            out[chunk] = (a_lo, a_hi);
                            if let Some(flip) = *flip {
                                out[flip] = (b_lo, b_hi);
                            }
                        }
                    }
                }
                chunk += 1;
            }
        }
    }

    fn gather_grouped_pairs_dyn(
        &self,
        tables: &[ColumnTable],
        branches: usize,
        row: usize,
        out: &mut [(F128, F128)],
    ) {
        let polys = tables.len().min(out.len());
        let mut chunk = 0;
        for group in &self.groups {
            let columns = group.widths().len();
            let side = branches * columns;
            let bytes = &group.bytes()[2 * row * side..(2 * row + 2) * side];
            let (lo_bytes, hi_bytes) = bytes.split_at(side);
            for offset in 0..columns {
                if chunk >= polys {
                    return;
                }
                let flip = self.flip(chunk, polys);
                out[chunk] = (
                    eval_single_packed(&tables[chunk], lo_bytes, columns, offset, branches),
                    eval_single_packed(&tables[chunk], hi_bytes, columns, offset, branches),
                );
                if let Some(flip) = flip {
                    out[flip] = (
                        eval_single_packed(&tables[flip], lo_bytes, columns, offset, branches),
                        eval_single_packed(&tables[flip], hi_bytes, columns, offset, branches),
                    );
                }
                chunk += 1;
            }
        }
    }

    #[inline(always)]
    fn fill_rows_const<const BRANCHES: usize>(
        &self,
        tables: &[ColumnTable],
        pairs: &[ChunkPairTable],
        out: &mut [F128],
    ) {
        let polys = tables.len();
        out.par_chunks_mut(ROW_MAJOR_MIN_CHUNK * polys)
            .enumerate()
            .for_each(|(block, dst_block)| {
                let rows = dst_block.len() / polys;
                let row_start = block * ROW_MAJOR_MIN_CHUNK;
                let mut chunk = 0;
                for group in &self.groups {
                    let columns = group.widths().len();
                    let span = BRANCHES * columns;
                    let base = &group.bytes()[row_start * span..(row_start + rows) * span];
                    for offset in 0..columns {
                        if chunk >= polys {
                            return;
                        }
                        match &pairs[chunk] {
                            ChunkPairTable::PairedPow2 {
                                flip,
                                bits,
                                pair_stride,
                                entries,
                            } => {
                                let (flip, bits, pair_stride) = (*flip, *bits, *pair_stride);
                                for r in 0..rows {
                                    let bytes = &base[r * span..];
                                    let (mut a, mut b) = (ZERO, ZERO);
                                    for pair in 0..BRANCHES / 2 {
                                        let lo = usize::from(bytes[(2 * pair) * columns + offset]);
                                        let hi =
                                            usize::from(bytes[(2 * pair + 1) * columns + offset]);
                                        let [av, bv] =
                                            entries[pair * pair_stride + ((lo << bits) | hi)];
                                        a += av;
                                        b += bv;
                                    }
                                    let row_out = &mut dst_block[r * polys..(r + 1) * polys];
                                    row_out[chunk] = a;
                                    row_out[flip] = b;
                                }
                            }
                            ChunkPairTable::DirectPair {
                                flip,
                                stride,
                                entries,
                            } => {
                                let (flip, stride) = (*flip, *stride);
                                for r in 0..rows {
                                    let bytes = &base[r * span..];
                                    let (mut a, mut b) = (ZERO, ZERO);
                                    for branch in 0..BRANCHES {
                                        let digit = usize::from(bytes[branch * columns + offset]);
                                        let [av, bv] = entries[branch * stride + digit];
                                        a += av;
                                        b += bv;
                                    }
                                    let row_out = &mut dst_block[r * polys..(r + 1) * polys];
                                    row_out[chunk] = a;
                                    row_out[flip] = b;
                                }
                            }
                            ChunkPairTable::Single { chunk: c, flip } => {
                                let main = &tables[*c];
                                let flip_table = flip.map(|f| &tables[f]);
                                for r in 0..rows {
                                    let bytes = &base[r * span..];
                                    let (a, b) = eval_pair_packed::<BRANCHES>(
                                        main, flip_table, bytes, columns, offset,
                                    );
                                    let row_out = &mut dst_block[r * polys..(r + 1) * polys];
                                    row_out[chunk] = a;
                                    if let Some(flip) = *flip {
                                        row_out[flip] = b;
                                    }
                                }
                            }
                        }
                        chunk += 1;
                    }
                }
            });
    }

    #[inline]
    fn direct(&self, column: usize) -> usize {
        if column < self.chunks.len() {
            column
        } else {
            self.certified[column - self.chunks.len()]
        }
    }

    #[inline]
    fn flip(&self, chunk: usize, polys: usize) -> Option<usize> {
        self.chunks[chunk]
            .mirror
            .map(|k| self.chunks.len() + k)
            .filter(|&column| column < polys)
    }

    #[inline]
    fn mask(&self, chunk: usize) -> usize {
        (1 << self.chunks[chunk].width) - 1
    }

    /// [`ChunkIndexSource::gather_values`], inlined per call so a literal
    /// `width` unrolls the branch loop and strides by shifts.
    #[inline(always)]
    fn values_at<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [&mut [F]],
        output_row: usize,
    ) {
        let polys = tables.len().min(out.len());
        let mut chunk = 0;
        for group in &self.groups {
            let columns = group.widths().len();
            let bytes = &group.bytes()[row * width * columns..(row + 1) * width * columns];
            for offset in 0..columns {
                if chunk >= polys {
                    return;
                }
                let flip = self.flip(chunk, polys);
                let mask = self.mask(chunk);
                let a = &tables[chunk];
                let a_stride = a.len() / width;
                if let Some(flip) = flip {
                    let b = &tables[flip];
                    let b_stride = b.len() / width;
                    let mut sums = (F::zero(), F::zero());
                    for branch in 0..width {
                        let digit = usize::from(bytes[branch * columns + offset]);
                        sums.0 += a[branch * a_stride + digit];
                        sums.1 += b[branch * b_stride + (digit ^ mask)];
                    }
                    out[chunk][output_row] = sums.0;
                    out[flip][output_row] = sums.1;
                } else {
                    let mut sum = F::zero();
                    for branch in 0..width {
                        let digit = usize::from(bytes[branch * columns + offset]);
                        sum += a[branch * a_stride + digit];
                    }
                    out[chunk][output_row] = sum;
                }
                chunk += 1;
            }
        }
    }

    /// [`ChunkIndexSource::gather_pairs`], inlined as [`Self::values_at`] is.
    #[inline(always)]
    fn pairs_at<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) {
        let polys = tables.len().min(out.len());
        let mut chunk = 0;
        for group in &self.groups {
            let columns = group.widths().len();
            let bytes = group.bytes();
            let side = width * columns;
            let start = 2 * row * side;
            for offset in 0..columns {
                if chunk >= polys {
                    return;
                }
                let flip = self.flip(chunk, polys);
                let mask = self.mask(chunk);
                let a = &tables[chunk];
                let a_stride = a.len() / width;
                if let Some(flip) = flip {
                    let b = &tables[flip];
                    let b_stride = b.len() / width;
                    let mut a_sum = (F::zero(), F::zero());
                    let mut b_sum = (F::zero(), F::zero());
                    for branch in 0..width {
                        let at = start + branch * columns + offset;
                        let lo = usize::from(bytes[at]);
                        let hi = usize::from(bytes[at + side]);
                        a_sum.0 += a[branch * a_stride + lo];
                        a_sum.1 += a[branch * a_stride + hi];
                        b_sum.0 += b[branch * b_stride + (lo ^ mask)];
                        b_sum.1 += b[branch * b_stride + (hi ^ mask)];
                    }
                    out[chunk] = a_sum;
                    out[flip] = b_sum;
                } else {
                    let mut a_sum = (F::zero(), F::zero());
                    for branch in 0..width {
                        let at = start + branch * columns + offset;
                        let lo = usize::from(bytes[at]);
                        let hi = usize::from(bytes[at + side]);
                        a_sum.0 += a[branch * a_stride + lo];
                        a_sum.1 += a[branch * a_stride + hi];
                    }
                    out[chunk] = a_sum;
                }
                chunk += 1;
            }
        }
    }
}

fn row(group: &PresentGroup, cycle: usize) -> &[u8] {
    let columns = group.widths().len();
    &group.bytes()[cycle * columns..(cycle + 1) * columns]
}

fn find_last_diff_in_slice(
    slice: &[u8],
    tail: &[u8],
    repeat: &[u8],
    base_cycle: usize,
) -> Option<usize> {
    let columns = tail.len();
    let total_rows = slice.len() / columns;
    let rep_bytes = repeat.len();
    let rep_rows = rep_bytes / columns;
    let rem_rows = total_rows % rep_rows;
    if rem_rows != 0 {
        let rem_start = total_rows - rem_rows;
        if let Some((rev_idx, _)) = slice[rem_start * columns..]
            .rchunks_exact(columns)
            .enumerate()
            .find(|(_, r)| *r != tail)
        {
            return Some(base_cycle + total_rows - 1 - rev_idx);
        }
    }
    let aligned = (total_rows - rem_rows) * columns;
    let (rev_chunk, chunk) = slice[..aligned]
        .rchunks_exact(rep_bytes)
        .enumerate()
        .find(|(_, c)| *c != repeat)?;
    let chunk_end_row = (total_rows - rem_rows) - rev_chunk * rep_rows;
    let (rev_idx, _) = chunk
        .rchunks_exact(columns)
        .enumerate()
        .find(|(_, r)| *r != tail)?;
    Some(base_cycle + chunk_end_row - 1 - rev_idx)
}

fn slice_matches_repeat(slice: &[u8], tail: &[u8], repeat: &[u8]) -> bool {
    let chunks = slice.chunks_exact(repeat.len());
    let rem = chunks.remainder();
    for chunk in chunks {
        if chunk != repeat {
            return false;
        }
    }
    rem.chunks_exact(tail.len()).all(|r| r == tail)
}

fn find_last_diff(bytes: &[u8], tail: &[u8], start: usize, cycles: usize) -> Option<usize> {
    const QUICK_ROWS: usize = 4096;
    const BLOCK_ROWS: usize = 65_536;
    const WAVE_BLOCKS: usize = 64;
    let columns = tail.len();
    let rep_rows = (512 / columns).max(1);
    let mut repeat = Vec::with_capacity(rep_rows * columns);
    for _ in 0..rep_rows {
        repeat.extend_from_slice(tail);
    }
    let quick_start = cycles.saturating_sub(QUICK_ROWS).max(start);
    if let Some(cycle) = find_last_diff_in_slice(
        &bytes[quick_start * columns..cycles * columns],
        tail,
        &repeat,
        quick_start,
    ) {
        return Some(cycle);
    }
    let mut wave_end = quick_start;
    while wave_end > start {
        let wave_start = wave_end.saturating_sub(WAVE_BLOCKS * BLOCK_ROWS).max(start);
        let rows = wave_end - wave_start;
        let blocks = rows.div_ceil(BLOCK_ROWS);
        let hit = (0..blocks)
            .into_par_iter()
            .filter(|&b| {
                let lo = wave_start + b * BLOCK_ROWS;
                let hi = (lo + BLOCK_ROWS).min(wave_end);
                !slice_matches_repeat(&bytes[lo * columns..hi * columns], tail, &repeat)
            })
            .max();
        if let Some(b) = hit {
            let lo = wave_start + b * BLOCK_ROWS;
            let hi = (lo + BLOCK_ROWS).min(wave_end);
            return find_last_diff_in_slice(&bytes[lo * columns..hi * columns], tail, &repeat, lo);
        }
        wave_end = wave_start;
    }
    None
}

impl ChunkIndexSource for ChunkDigits {
    fn num_columns(&self) -> usize {
        self.chunks.len() + self.certified.len()
    }
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn constant_suffix_start(&self) -> usize {
        self.prefix_cycles
    }
    #[inline]
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        let chunk = self.direct(column);
        let source = &self.chunks[chunk];
        let digit = usize::from(row(&self.groups[source.group], cycle)[source.offset]);
        Some(if column == chunk {
            digit
        } else {
            digit ^ self.mask(chunk)
        })
    }
    fn index_bound(&self, column: usize) -> Option<usize> {
        Some(1 << self.chunks[self.direct(column)].width)
    }

    #[inline]
    fn gather_packed_values<F: JoltField>(
        &self,
        gather: GatherRow<'_, F, (&mut [&mut [F]], usize)>,
    ) -> bool {
        let (tables, width, row, (out, output_row)) = gather.into_parts();
        match width {
            1 => self.values_at(tables, 1, row, out, output_row),
            2 => self.values_at(tables, 2, row, out, output_row),
            4 => self.values_at(tables, 4, row, out, output_row),
            8 => self.values_at(tables, 8, row, out, output_row),
            _ => self.values_at(tables, width, row, out, output_row),
        }
        true
    }

    #[inline]
    fn gather_packed_pairs<F: JoltField>(&self, gather: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        let (tables, width, row, out) = gather.into_parts();
        match width {
            1 => self.pairs_at(tables, 1, row, out),
            2 => self.pairs_at(tables, 2, row, out),
            4 => self.pairs_at(tables, 4, row, out),
            8 => self.pairs_at(tables, 8, row, out),
            _ => self.pairs_at(tables, width, row, out),
        }
        true
    }
}

impl RowMajorSource for ChunkDigits {
    fn allows_absence(&self) -> bool {
        false
    }

    fn packed_complement_mask(&self, column: usize) -> Option<usize> {
        if column >= self.chunks.len() {
            Some(self.mask(self.certified[column - self.chunks.len()]))
        } else {
            None
        }
    }

    fn fill_row_major_doubled(&self, grouped: &GroupedBranchTables, rows: usize, out: &mut [F128]) {
        if rows == 0 || grouped.columns().is_empty() {
            return;
        }
        let tables = grouped.columns();
        let polys = tables.len();
        let branches = grouped.branches();
        let prefix_rows = self.prefix_cycles.div_ceil(branches).min(rows);
        let (prefix_out, suffix_out) = out.split_at_mut(prefix_rows * polys);
        if prefix_rows > 0 {
            match branches {
                2 => {
                    let pairs = build_chunk_pairs(self, tables);
                    self.fill_rows_const::<2>(tables, &pairs, prefix_out);
                }
                4 => {
                    let pairs = build_chunk_pairs(self, tables);
                    self.fill_rows_const::<4>(tables, &pairs, prefix_out);
                }
                8 => {
                    let pairs = build_chunk_pairs(self, tables);
                    self.fill_rows_const::<8>(tables, &pairs, prefix_out);
                }
                16 => {
                    let pairs = build_chunk_pairs(self, tables);
                    self.fill_rows_const::<16>(tables, &pairs, prefix_out);
                }
                branches => {
                    prefix_out
                        .par_chunks_exact_mut(polys)
                        .enumerate()
                        .with_min_len(ROW_MAJOR_MIN_CHUNK)
                        .for_each(|(row, dst)| {
                            let mut chunk = 0;
                            for group in &self.groups {
                                let columns = group.widths().len();
                                let span = branches * columns;
                                let bytes = &group.bytes()[row * span..(row + 1) * span];
                                for offset in 0..columns {
                                    if chunk >= polys {
                                        return;
                                    }
                                    let flip = self.flip(chunk, polys);
                                    dst[chunk] = eval_single_packed(
                                        &tables[chunk],
                                        bytes,
                                        columns,
                                        offset,
                                        branches,
                                    );
                                    if let Some(flip) = flip {
                                        dst[flip] = eval_single_packed(
                                            &tables[flip],
                                            bytes,
                                            columns,
                                            offset,
                                            branches,
                                        );
                                    }
                                    chunk += 1;
                                }
                            }
                        });
                }
            }
        }
        if !suffix_out.is_empty() {
            let last_row = rows - 1;
            let mut tail_row = vec![ZERO; polys];
            let mut chunk = 0;
            for group in &self.groups {
                let columns = group.widths().len();
                let span = branches * columns;
                let bytes = &group.bytes()[last_row * span..(last_row + 1) * span];
                for offset in 0..columns {
                    if chunk >= polys {
                        break;
                    }
                    let flip = self.flip(chunk, polys);
                    tail_row[chunk] =
                        eval_single_packed(&tables[chunk], bytes, columns, offset, branches);
                    if let Some(flip) = flip {
                        tail_row[flip] =
                            eval_single_packed(&tables[flip], bytes, columns, offset, branches);
                    }
                    chunk += 1;
                }
            }
            suffix_out
                .par_chunks_mut(1024 * polys)
                .for_each(|chunk_out| {
                    for row_dst in chunk_out.chunks_exact_mut(polys) {
                        row_dst.copy_from_slice(&tail_row);
                    }
                });
        }
    }

    fn fill_row_major_fused(
        &self,
        tables: &[Vec<F128>],
        width: usize,
        challenge: F128,
        rows: usize,
        out: &mut [F128],
    ) {
        let polys = tables.len();
        if rows == 0 || polys == 0 {
            return;
        }
        out.par_chunks_exact_mut(polys)
            .enumerate()
            .with_min_len(ROW_MAJOR_MIN_CHUNK)
            .for_each_init(
                || vec![(ZERO, ZERO); polys],
                |pairs, (row, dst)| {
                    match width {
                        1 => self.pairs_at(tables, 1, row, pairs),
                        2 => self.pairs_at(tables, 2, row, pairs),
                        4 => self.pairs_at(tables, 4, row, pairs),
                        8 => self.pairs_at(tables, 8, row, pairs),
                        _ => self.pairs_at(tables, width, row, pairs),
                    }
                    for (slot, &(lo, hi)) in dst.iter_mut().zip(pairs.iter()) {
                        *slot = bind_pair(lo, hi, challenge);
                    }
                },
            );
    }
}
