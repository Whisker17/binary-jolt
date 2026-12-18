use super::banks::{fold_slots, BankRecipe, BankState, SlotMaps, SlotValues};
use super::materialize::phi_bit_mask;
use super::read::{dot_phi, ConstantCube, EqualityWeight, ProjectionPrefix};
use super::{eq_index, equality_table, PointsError};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_kernels::packed::buckets::{BucketPlacement, ByteBuckets};
use binary_jolt_kernels::round::{bind_pair, eq::eq_table};
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use jolt_poly::bind_prefix_in_place;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use tracing::field::Empty;

const WAVE_BASE: usize = 2048;
const WAVE_CHUNK_PAIRS: usize = 1024;

pub(super) struct ZeroInterval {
    pub(super) start: usize,
    pub(super) values: Vec<F128>,
}

impl ZeroInterval {
    pub(super) fn at(&self, index: usize) -> F128 {
        index
            .checked_sub(self.start)
            .and_then(|offset| self.values.get(offset))
            .copied()
            .unwrap_or_default()
    }

    pub(super) fn bind(&mut self, challenge: F128) {
        if self.values.is_empty() {
            self.start /= 2;
            return;
        }
        if self.start.is_multiple_of(2) {
            let _ = bind_prefix_in_place(&mut self.values, challenge, F128::zero());
            self.start /= 2;
            return;
        }
        let old_len = self.values.len();
        let new_start = self.start / 2;
        let new_len = (self.start + old_len).div_ceil(2) - new_start;
        let base_end = WAVE_BASE.min(new_len);
        self.bind_base(challenge, base_end);
        let mut w_start = base_end;
        while w_start < new_len {
            let split = 2 * w_start - 1;
            let w_end = split.min(new_len);
            let (dst_all, src_all) = self.values.split_at_mut(split);
            let dst = &mut dst_all[w_start..w_end];
            let src = &src_all[..old_len - split];
            let full = dst.len().min(src.len() / 2);
            dst[..full]
                .par_chunks_mut(WAVE_CHUNK_PAIRS)
                .zip(src[..2 * full].par_chunks(2 * WAVE_CHUNK_PAIRS))
                .for_each(|(dst_chunk, src_chunk)| {
                    for (slot, &[lo, hi]) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<2>().0)
                    {
                        *slot = bind_pair(lo, hi, challenge);
                    }
                });
            if full < dst.len() {
                dst[full] = bind_pair(src[2 * full], F128::zero(), challenge);
            }
            w_start = w_end;
        }
        self.values.truncate(new_len);
        self.start = new_start;
    }

    fn bind_base(&mut self, challenge: F128, base_end: usize) {
        let old_len = self.values.len();
        let odd = self.start & 1;
        if odd != 0 {
            self.values[0] = bind_pair(F128::zero(), self.values[0], challenge);
        }
        let pairs = (base_end - odd).min((old_len - odd) / 2);
        F128::fold_adjacent_assign(&mut self.values[odd..odd + 2 * pairs], challenge);
        if odd + pairs < base_end {
            self.values[odd + pairs] = bind_pair(self.values[old_len - 1], F128::zero(), challenge);
        }
    }

    /// Binds this interval by `challenge` in-place via safe pair-aligned dyadic waves
    /// while accumulating `[Σ w(p) a_p, Σ w(p) (a_p + b_p)]` over supported pairs
    /// `(a_p, b_p) = (new[2p], new[2p + 1])` in a single memory pass.
    pub(super) fn bind_and_sum_pairs(
        &mut self,
        challenge: F128,
        support: (usize, usize),
        low: &[F128],
        high: &[F128],
    ) -> Result<[F128; 2], SumcheckError<F128>> {
        if self.values.is_empty() {
            self.start /= 2;
            return Ok([F128::zero(); 2]);
        }
        let old_len = self.values.len();
        let odd = self.start & 1;
        let new_start = self.start / 2;
        let new_len = (self.start + old_len).div_ceil(2) - new_start;
        let start = (new_start / 2).max(support.0);
        let end = (new_start + new_len).div_ceil(2).min(support.1);
        if start >= end {
            self.bind(challenge);
            return Ok([F128::zero(); 2]);
        }

        let width = low.len();
        debug_assert!(width.is_power_of_two());
        let shift = width.trailing_zeros();
        let new_align = new_start & 1;
        let base_end = (WAVE_BASE - new_align).min(new_len);
        self.bind_base(challenge, base_end);

        let mut total = [F128::zero(); 2];
        let base_p_start = (new_start / 2).max(start);
        let base_p_end = (new_start + base_end).div_ceil(2).min(end);
        if base_p_start < base_p_end {
            let mut tile = base_p_start >> shift;
            let mut scale = eq_index(high, tile).map_err(SumcheckError::backend)?;
            let mut acc = [F128Accumulator::default(); 2];
            for p in base_p_start..base_p_end {
                let next_tile = p >> shift;
                if next_tile != tile {
                    total[0] += scale * std::mem::take(&mut acc[0]).reduce();
                    total[1] += scale * std::mem::take(&mut acc[1]).reduce();
                    tile = next_tile;
                    scale = eq_index(high, tile).map_err(SumcheckError::backend)?;
                }
                let a = (2 * p)
                    .checked_sub(new_start)
                    .filter(|&i| i < base_end)
                    .map_or_else(F128::zero, |i| self.values[i]);
                let b = (2 * p + 1)
                    .checked_sub(new_start)
                    .filter(|&i| i < base_end)
                    .map_or_else(F128::zero, |i| self.values[i]);
                let w = low[p & (width - 1)];
                acc[0].fmadd(w, a);
                acc[1].fmadd(w, a + b);
            }
            total[0] += scale * acc[0].reduce();
            total[1] += scale * acc[1].reduce();
        }

        let mut w_start = base_end;
        while w_start < new_len {
            let split = 2 * w_start - odd;
            let mut w_end = split.min(new_len);
            if w_end < new_len && !(new_start + w_end).is_multiple_of(2) {
                w_end -= 1;
            }
            let wave_p_start = usize::midpoint(new_start, w_start);
            let (dst_all, src_all) = self.values.split_at_mut(split);
            let dst = &mut dst_all[w_start..w_end];
            let src = &src_all[..old_len - split];
            let wave_sums = dst
                .par_chunks_mut(2 * WAVE_CHUNK_PAIRS)
                .enumerate()
                .map(
                    |(chunk_idx, dst_chunk)| -> Result<[F128; 2], SumcheckError<F128>> {
                        let src_offset = (chunk_idx * 4 * WAVE_CHUNK_PAIRS).min(src.len());
                        let src_chunk = &src[src_offset..];
                        let chunk_p_start = wave_p_start + chunk_idx * WAVE_CHUNK_PAIRS;
                        let pairs = dst_chunk.len().div_ceil(2);
                        let mut out = [F128::zero(); 2];
                        let full = (dst_chunk.len() / 2).min(src_chunk.len() / 4);
                        let lo = start.saturating_sub(chunk_p_start).min(full);
                        let hi = end.saturating_sub(chunk_p_start).min(full);
                        let inputs = src_chunk.as_chunks::<4>().0;
                        let outputs = dst_chunk.as_chunks_mut::<2>().0;
                        let bind = |[a, b, c, d]: [F128; 4]| {
                            [bind_pair(a, b, challenge), bind_pair(c, d, challenge)]
                        };
                        for i in (0..lo).chain(hi..full) {
                            outputs[i] = bind(inputs[i]);
                        }

                        let mut first = lo;
                        while first < hi {
                            let p = chunk_p_start + first;
                            let offset = p & (width - 1);
                            let last = hi.min(first + width - offset);
                            let scale =
                                eq_index(high, p >> shift).map_err(SumcheckError::backend)?;
                            let mut acc = [F128Accumulator::default(); 2];
                            for ((dst, &src), &w) in outputs[first..last]
                                .iter_mut()
                                .zip(&inputs[first..last])
                                .zip(&low[offset..])
                            {
                                let [a, b] = bind(src);
                                *dst = [a, b];
                                acc[0].fmadd(w, a);
                                acc[1].fmadd(w, a + b);
                            }
                            out[0] += scale * acc[0].reduce();
                            out[1] += scale * acc[1].reduce();
                            first = last;
                        }

                        // Only the last wave can end inside a pair.
                        if full < pairs {
                            let tail = &src_chunk[4 * full..];
                            let mut padded = [F128::zero(); 4];
                            padded[..tail.len()].copy_from_slice(tail);
                            let [a, b] = bind(padded);
                            let dst = &mut dst_chunk[2 * full..];
                            dst.copy_from_slice(&[a, b][..dst.len()]);
                            let p = chunk_p_start + full;
                            if (start..end).contains(&p) {
                                let scale =
                                    eq_index(high, p >> shift).map_err(SumcheckError::backend)?;
                                let w = scale * low[p & (width - 1)];
                                out[0] += w * a;
                                out[1] += w * (a + b);
                            }
                        }
                        Ok(out)
                    },
                )
                .try_reduce(
                    || [F128::zero(); 2],
                    |left, right| Ok([left[0] + right[0], left[1] + right[1]]),
                )?;
            total[0] += wave_sums[0];
            total[1] += wave_sums[1];
            w_start = w_end;
        }

        self.values.truncate(new_len);
        self.start = new_start;
        Ok(total)
    }
}

pub(super) fn equality_range(
    point: &[F128],
    mut start: usize,
    len: usize,
) -> Result<Vec<F128>, PointsError> {
    let mut values = Vec::with_capacity(len);
    while values.len() < len {
        let remaining = len - values.len();
        let variables = (start.trailing_zeros() as usize).min(remaining.ilog2() as usize);
        let count = 1 << variables;
        let high = eq_index(&point[variables..], start >> variables)?;
        if high.is_zero() {
            values.resize(values.len() + count, F128::zero());
        } else {
            let mut low = eq_table(&point[..variables], None);
            if high != F128::one() {
                low.par_iter_mut().for_each(|value| *value *= high);
            }
            values.extend(low);
        }
        start += count;
    }
    Ok(values)
}

pub(super) struct SourcePattern {
    pub(super) start: usize,
    pub(super) log_rows: usize,
    pub(super) period_bits: usize,
    pub(super) pattern: Vec<u64>,
    pub(super) retained_rows: usize,
    pub(super) discovery_words: usize,
}

impl SourcePattern {
    pub(super) fn new(
        rows: &[BitsRow],
        word: usize,
        start: usize,
        log_rows: usize,
        period_bits: usize,
    ) -> Self {
        let period = 1 << period_bits;
        let len = 1 << log_rows;
        let end = start + len;
        let pattern: Vec<_> = rows[end - period..end]
            .iter()
            .map(|row| row[word])
            .collect();
        // The reverse comparison pins every omitted source word to the chosen periodic baseline.
        let slice = &rows[start..end];
        let mismatch = find_last_pattern_mismatch(slice, word, &pattern);
        let (retained_rows, discovery_words) = mismatch.map_or((0, len), |(skipped, offset)| {
            (len - skipped * period, skipped * period + offset + 1)
        });
        Self {
            start,
            log_rows,
            period_bits,
            pattern,
            retained_rows,
            discovery_words: discovery_words + period,
        }
    }

    /// The pattern of an aligned subregion, read off this discovery without another scan:
    /// rows from the retained end on repeat `pattern`, and rows before it stay retained.
    fn restrict(&self, rows: &[BitsRow], word: usize, start: usize, log_rows: usize) -> Self {
        let period = self.pattern.len();
        let end = start + (1 << log_rows);
        let retained_end = self.start + self.retained_rows;
        Self {
            start,
            log_rows,
            period_bits: self.period_bits,
            pattern: rows[end - period..end]
                .iter()
                .map(|row| row[word])
                .collect(),
            retained_rows: retained_end.clamp(start, end) - start,
            discovery_words: 0,
        }
    }
}

/// One source word's periodic patterns, with one discovery scan per unfolded bank rectangle.
#[derive(Default)]
pub(super) struct SourceDiscovery {
    pub(super) scans: BTreeMap<(usize, usize, usize), Arc<SourcePattern>>,
    folded: BTreeMap<(usize, usize, usize), Arc<SourcePattern>>,
}

impl SourceDiscovery {
    pub(super) fn pattern(
        &mut self,
        sheet_rows: &[BitsRow],
        sheet_start: usize,
        word: usize,
        recipe: &BankRecipe,
    ) -> Arc<SourcePattern> {
        let region = |rect: Rect| {
            (
                rect.row as usize - sheet_start,
                rect.log_rows as usize,
                recipe.slot_bits,
            )
        };
        let unfolded = region(recipe.discovery);
        let scan = self.scans.entry(unfolded).or_insert_with(|| {
            Arc::new(SourcePattern::new(
                sheet_rows, word, unfolded.0, unfolded.1, unfolded.2,
            ))
        });
        let folded = region(recipe.rect);
        if folded == unfolded {
            return Arc::clone(scan);
        }
        Arc::clone(
            self.folded
                .entry(folded)
                .or_insert_with(|| Arc::new(scan.restrict(sheet_rows, word, folded.0, folded.1))),
        )
    }

    pub(super) fn discover_all(
        &mut self,
        sheet_rows: &[BitsRow],
        sheet_start: usize,
        word: usize,
        recipes: &[BankRecipe],
    ) -> Vec<Arc<SourcePattern>> {
        let mut keys: Vec<(usize, usize, usize)> = recipes
            .iter()
            .map(|recipe| {
                (
                    recipe.discovery.row as usize - sheet_start,
                    recipe.discovery.log_rows as usize,
                    recipe.slot_bits,
                )
            })
            .filter(|key| !self.scans.contains_key(key))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let discovered: Vec<((usize, usize, usize), Arc<SourcePattern>)> = keys
            .into_par_iter()
            .map(|key| {
                let pat = SourcePattern::new(sheet_rows, word, key.0, key.1, key.2);
                (key, Arc::new(pat))
            })
            .collect();
        for (key, pat) in discovered {
            let _ = self.scans.insert(key, pat);
        }
        recipes
            .iter()
            .map(|recipe| self.pattern(sheet_rows, sheet_start, word, recipe))
            .collect()
    }

    pub(super) fn discovery_words(&self) -> usize {
        self.scans
            .values()
            .map(|pattern| pattern.discovery_words)
            .sum()
    }
}

pub(super) struct WordSource {
    pub(super) sheet_start: usize,
    pub(super) word: usize,
    pub(super) log_t: usize,
    pub(super) regions: [Arc<SourcePattern>; 1],
}

impl WordSource {
    pub(super) fn materialize(
        &self,
        phi: &[F128; 64],
        point: Vec<F128>,
        rect: Rect,
        slot_bits: usize,
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<BankState, SumcheckError<F128>> {
        let region = &self.regions[0];
        let source_words = region.retained_rows + region.pattern.len();
        let span = tracing::debug_span!(
            "mext.reduce_cycles.hull.materialize",
            hull_rows = 1usize << rect.log_rows,
            source_words = region.retained_rows,
            pattern_words = region.pattern.len(),
            packed_word_lifts = if slot_bits <= 4 { source_words } else { 0 },
            products = if slot_bits <= 4 {
                64usize << bound.len()
            } else {
                0
            },
            retained_capacity = Empty,
        );
        let _entered = span.enter();
        let state = if slot_bits <= 4 {
            BankState::materialized(phi, point, rect, slot_bits, self, rows, bound)?
        } else {
            self.project_hull(phi, point, rect, slot_bits, rows, bound)?
        };
        if let BankState::Materialized { intervals, .. } = &state {
            let _ = span.record(
                "retained_capacity",
                intervals
                    .iter()
                    .map(|interval| interval.values.capacity())
                    .sum::<usize>(),
            );
        }
        Ok(state)
    }
}

/// Reusable per-worker bucket storage for [`project_tile_words_with_scratch`].
#[derive(Default)]
pub(super) struct TileBucketScratch {
    buckets: Vec<F128>,
}

/// Projects masked 64-bit words across one equality tile using 257-strided byte
/// buckets when the tile and active mask amortize readout, else direct bit scans.
#[cfg(test)]
pub(super) fn project_tile_words(
    tile: &[F128],
    mask: u64,
    start: usize,
    word_at: &impl Fn(usize) -> u64,
) -> [F128; 64] {
    project_tile_words_with_scratch(
        &mut TileBucketScratch::default(),
        tile,
        mask,
        start,
        word_at,
    )
}

/// [`project_tile_words`] reusing a caller-owned zeroed bucket buffer across tiles.
#[expect(
    clippy::expect_used,
    reason = "fixed 8-byte bucket buffer holds eight complete 256-entry positions"
)]
pub(super) fn project_tile_words_with_scratch(
    scratch: &mut TileBucketScratch,
    tile: &[F128],
    mask: u64,
    start: usize,
    word_at: &impl Fn(usize) -> u64,
) -> [F128; 64] {
    if tile.len() < 256 || mask.count_ones() <= 8 {
        let mut output = [F128::zero(); 64];
        for (row, &weight) in tile.iter().enumerate() {
            let mut word = word_at(start + row) & mask;
            while word != 0 {
                output[word.trailing_zeros() as usize] += weight;
                word &= word - 1;
            }
        }
        return output;
    }
    const STRIDE: usize = BucketPlacement::Byte.position_offset(1);
    if scratch.buckets.is_empty() {
        scratch.buckets.resize(8 * STRIDE, F128::zero());
    }
    let buckets = &mut scratch.buckets[..8 * STRIDE];
    let mut lo_touched = false;
    let mut hi_touched = false;
    for (row, &weight) in tile.iter().enumerate() {
        let word = word_at(start + row) & mask;
        if word == 0 {
            continue;
        }
        let lo = word as u32;
        if lo != 0 {
            lo_touched = true;
            buckets[(lo & 0xff) as usize] += weight;
            buckets[STRIDE + ((lo >> 8) & 0xff) as usize] += weight;
            buckets[2 * STRIDE + ((lo >> 16) & 0xff) as usize] += weight;
            buckets[3 * STRIDE + (lo >> 24) as usize] += weight;
        }
        let hi = (word >> 32) as u32;
        if hi != 0 {
            hi_touched = true;
            buckets[4 * STRIDE + (hi & 0xff) as usize] += weight;
            buckets[5 * STRIDE + ((hi >> 8) & 0xff) as usize] += weight;
            buckets[6 * STRIDE + ((hi >> 16) & 0xff) as usize] += weight;
            buckets[7 * STRIDE + (hi >> 24) as usize] += weight;
        }
    }
    let mut output = [F128::zero(); 64];
    let mask_bytes = mask.to_le_bytes();
    let range = match (lo_touched, hi_touched) {
        (false, false) => return output,
        (true, false) => 0..4,
        (false, true) => 4..8,
        (true, true) => 0..8,
    };
    for byte_slot in range {
        let base = byte_slot * STRIDE;
        let slot = &mut buckets[base..base + ByteBuckets::ENTRIES_PER_POSITION];
        if mask_bytes[byte_slot] != 0 {
            let entries: &[F128; ByteBuckets::ENTRIES_PER_POSITION] =
                (&*slot).try_into().expect("complete byte bucket");
            output[8 * byte_slot..8 * byte_slot + 8]
                .copy_from_slice(&ByteBuckets::position_bits(entries));
            slot.fill(F128::zero());
        } else {
            slot[0] = F128::zero();
        }
    }
    output
}

/// Projects every periodic slot's residual bits across `equality` into `[F128; 64]`
/// per slot using parallel L1D byte-bucket chunks without per-record `F128` products.
pub(super) fn project_slot_residuals(
    rows: &[BitsRow],
    base_row: usize,
    word: usize,
    pattern: &[u64],
    equality: &[F128],
    mask: u64,
) -> Vec<[F128; 64]> {
    let period = pattern.len();
    let chunk_records = if period >= 16 { 1024 } else { 4096 };
    if equality.len() <= chunk_records {
        let mut scratch = TileBucketScratch::default();
        return pattern
            .iter()
            .enumerate()
            .map(|(slot, &pat)| {
                project_tile_words_with_scratch(&mut scratch, equality, mask, 0, &|record| {
                    rows[base_row + record * period + slot][word] ^ pat
                })
            })
            .collect();
    }
    if mask.count_ones() <= 8 {
        return equality
            .par_chunks(chunk_records)
            .enumerate()
            .fold(
                || vec![[F128::zero(); 64]; period],
                |mut totals, (chunk_idx, eq_chunk)| {
                    let rec_start = chunk_idx * chunk_records;
                    for (offset, &weight) in eq_chunk.iter().enumerate() {
                        if weight.is_zero() {
                            continue;
                        }
                        let row_base = base_row + (rec_start + offset) * period;
                        let rec_rows = &rows[row_base..row_base + period];
                        for ((slot_totals, row), &pat) in
                            totals.iter_mut().zip(rec_rows).zip(pattern)
                        {
                            let mut w = (row[word] ^ pat) & mask;
                            while w != 0 {
                                slot_totals[w.trailing_zeros() as usize] += weight;
                                w &= w - 1;
                            }
                        }
                    }
                    totals
                },
            )
            .reduce(
                || vec![[F128::zero(); 64]; period],
                |mut left, right| {
                    for (l_slot, r_slot) in left.iter_mut().zip(right) {
                        for (a, b) in l_slot.iter_mut().zip(r_slot) {
                            *a += b;
                        }
                    }
                    left
                },
            );
    }
    equality
        .par_chunks(chunk_records)
        .enumerate()
        .fold(
            || {
                (
                    vec![[F128::zero(); 64]; period],
                    TileBucketScratch::default(),
                )
            },
            |(mut totals, mut scratch), (chunk_idx, eq_chunk)| {
                let rec_start = chunk_idx * chunk_records;
                for (slot, &pat) in pattern.iter().enumerate() {
                    let projected = project_tile_words_with_scratch(
                        &mut scratch,
                        eq_chunk,
                        mask,
                        rec_start,
                        &|record| rows[base_row + record * period + slot][word] ^ pat,
                    );
                    for (dst, value) in totals[slot].iter_mut().zip(projected) {
                        *dst += value;
                    }
                }
                (totals, scratch)
            },
        )
        .map(|(totals, _)| totals)
        .reduce(
            || vec![[F128::zero(); 64]; period],
            |mut left, right| {
                for (l_slot, r_slot) in left.iter_mut().zip(right) {
                    for (a, b) in l_slot.iter_mut().zip(r_slot) {
                        *a += b;
                    }
                }
                left
            },
        )
}

pub(super) fn eval_phi_word(phi: &[F128; 64], mut word: u64) -> F128 {
    let mut sum = F128::zero();
    while word != 0 {
        sum += phi[word.trailing_zeros() as usize];
        word &= word - 1;
    }
    sum
}

fn find_last_pattern_mismatch(
    slice: &[BitsRow],
    word: usize,
    pattern: &[u64],
) -> Option<(usize, usize)> {
    const PAR_MIN_ROWS: usize = 65_536;
    let period = pattern.len();
    let total_periods = slice.len() / period;
    if slice.len() < PAR_MIN_ROWS || total_periods < 64 {
        return slice
            .rchunks_exact(period)
            .enumerate()
            .find_map(|(skipped, chunk)| {
                chunk
                    .iter()
                    .zip(pattern)
                    .position(|(row, &value)| row[word] != value)
                    .map(|offset| (skipped, offset))
            });
    }
    let quick_periods = 256.min(total_periods);
    let quick_start = (total_periods - quick_periods) * period;
    if let Some(hit) = slice[quick_start..]
        .rchunks_exact(period)
        .enumerate()
        .find_map(|(skipped, chunk)| {
            chunk
                .iter()
                .zip(pattern)
                .position(|(row, &value)| row[word] != value)
                .map(|offset| (skipped, offset))
        })
    {
        return Some(hit);
    }
    let block_periods = (16_384 / period).max(64);
    let wave_blocks = 64;
    let mut wave_end = total_periods - quick_periods;
    while wave_end > 0 {
        let wave_start = wave_end.saturating_sub(wave_blocks * block_periods);
        let blocks = (wave_end - wave_start).div_ceil(block_periods);
        let hit = (0..blocks)
            .into_par_iter()
            .filter_map(|b| {
                let lo = wave_start + b * block_periods;
                let hi = (lo + block_periods).min(wave_end);
                slice[lo * period..hi * period]
                    .rchunks_exact(period)
                    .enumerate()
                    .find_map(|(rev_in_block, chunk)| {
                        chunk
                            .iter()
                            .zip(pattern)
                            .position(|(row, &value)| row[word] != value)
                            .map(|offset| {
                                let period_idx = hi - 1 - rev_in_block;
                                (period_idx, offset)
                            })
                    })
            })
            .max_by_key(|&(period_idx, _)| period_idx);
        if let Some((period_idx, offset)) = hit {
            return Some((total_periods - 1 - period_idx, offset));
        }
        wave_end = wave_start;
    }
    None
}

impl WordSource {
    #[cfg(test)]
    pub(super) fn slot_coefficients(
        &self,
        phi: &[[F128; 64]],
        equality: &[F128],
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        self.slot_coefficients_cached(
            phi,
            &mut SlotValues::Records(equality.to_vec()),
            rows,
            bound,
        )
    }

    pub(super) fn slot_coefficients_cached(
        &self,
        phi: &[[F128; 64]],
        values: &mut SlotValues,
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        let own = &self.regions[0];
        let period = own.pattern.len();
        let span = tracing::debug_span!(
            "mext.reduce_cycles.slots",
            packed_word_lifts = Empty,
            source_words = Empty,
            supported_pairs = Empty,
            map_products = Empty,
            record_products = Empty,
        );
        let _entered = span.enter();
        // Project the record dimension once. Subsequent slot binds commute with
        // this sum and can only shrink the set of bits reached by phi.
        if let SlotValues::Records(equality) = values {
            if period <= 32 || (period <= 1024 && equality.len() < 128) {
                let mask = phi.iter().fold(0, |m, slot| m | phi_bit_mask(slot));
                let mut projected = project_slot_residuals(
                    rows,
                    self.sheet_start + own.start,
                    self.word,
                    &own.pattern,
                    equality,
                    mask,
                );
                for (slot, &pattern) in projected.iter_mut().zip(&own.pattern) {
                    let mut bits = pattern & mask;
                    while bits != 0 {
                        slot[bits.trailing_zeros() as usize] += F128::one();
                        bits &= bits - 1;
                    }
                }
                for &challenge in bound {
                    fold_slots(&mut projected, challenge);
                }
                let _ = span.record("source_words", period * equality.len());
                *values = SlotValues::Projected(projected);
            }
        }
        let equality = match values {
            SlotValues::Records(equality) => equality,
            SlotValues::Projected(projected) => {
                let mut sums = [F128Accumulator::default(); 3];
                for ([p0, p1], [v0, v1]) in phi
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(projected.as_chunks::<2>().0)
                {
                    for i in 0..64 {
                        sums[0].fmadd(p0[i], v0[i]);
                        sums[1].fmadd(p1[i], v1[i]);
                        sums[2].fmadd(p0[i] + p1[i], v0[i] + v1[i]);
                    }
                }
                let _ = span.record("supported_pairs", phi.len() / 2);
                let _ = span.record("record_products", 3 * 64 * phi.len() / 2);
                let [c0, at_one, c2] = sums.map(Accumulator::reduce);
                return Ok([c0, c0 + at_one + c2, c2]);
            }
        };
        // Each map occupies 64 KiB, so a tile holds 1 MiB per running bank.
        const MAPS_PER_TILE: usize = 16;
        let round_bit = 1 << bound.len();
        let prefix_mask = round_bit - 1;
        let (low, high) = bound.split_at(bound.len().min(MAPS_PER_TILE.ilog2() as usize));
        let low = equality_table(low).map_err(SumcheckError::backend)?;
        let maps_count = phi.len() / 2 * round_bit;
        let _ = span.record("map_products", 128 * maps_count);
        let mut coefficients = [F128::zero(); 3];
        let mut pairs = 0;
        let mut record_products = 0;
        for first in (0..maps_count).step_by(MAPS_PER_TILE) {
            let end = maps_count.min(first + MAPS_PER_TILE);
            let scale = eq_index(high, (first & prefix_mask) / low.len())
                .map_err(SumcheckError::backend)?;
            let maps: Vec<_> = (first..end)
                .map(|index| {
                    let pair = &phi.as_chunks::<2>().0[index / round_bit];
                    let weight = low[index % low.len()];
                    let weight = if high.is_empty() {
                        weight
                    } else {
                        weight * scale
                    };
                    let slot = ((index & !prefix_mask) << 1) | (index & prefix_mask);
                    (slot, SlotMaps::new(weight, &pair[0], &pair[1]))
                })
                .collect();
            for (slot, map) in &maps {
                map.accumulate(
                    &mut coefficients,
                    own.pattern[*slot],
                    own.pattern[*slot + round_bit],
                );
            }
            let (residual, records) = equality
                .par_iter()
                .enumerate()
                .with_min_len(1024)
                .filter(|(_, weight)| !weight.is_zero())
                .fold(
                    || ([F128Accumulator::default(); 3], 0usize),
                    |(mut acc, count), (record, &weight)| {
                        let mut sums = [F128::zero(); 3];
                        let start = self.sheet_start + own.start + record * own.pattern.len();
                        for (slot, map) in &maps {
                            let low = rows[start + slot][self.word] ^ own.pattern[*slot];
                            let high = rows[start + slot + round_bit][self.word]
                                ^ own.pattern[*slot + round_bit];
                            map.accumulate(&mut sums, low, high);
                        }
                        for (dst, sum) in acc.iter_mut().zip(sums) {
                            dst.fmadd(weight, sum);
                        }
                        (acc, count + 1)
                    },
                )
                .reduce(
                    || ([F128Accumulator::default(); 3], 0),
                    |(mut left, a), (right, b)| {
                        for (l, r) in left.iter_mut().zip(right) {
                            l.merge(r);
                        }
                        (left, a + b)
                    },
                );
            for (coefficient, term) in coefficients.iter_mut().zip(residual) {
                *coefficient += term.reduce();
            }
            pairs += records * maps.len();
            record_products += 3 * records;
        }
        let _ = span.record("source_words", 2 * pairs);
        let _ = span.record("packed_word_lifts", 2 * (pairs + maps_count));
        let _ = span.record("supported_pairs", pairs);
        let _ = span.record("record_products", record_products);
        Ok(coefficients)
    }

    /// Large public slot cubes use one shared prefix and the bounded word
    /// projector instead of allocating a lookup map for each slot value.
    pub(super) fn project_hull(
        &self,
        phi: &[F128; 64],
        point: Vec<F128>,
        rect: Rect,
        slot_bits: usize,
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<BankState, SumcheckError<F128>> {
        let own = &self.regions[0];
        let start = self.sheet_start + own.start;
        let prefix = ProjectionPrefix::new(bound).map_err(SumcheckError::backend)?;
        let width = own.pattern.len();
        let projects = 1 + own.retained_rows / width;
        let tiles = prefix.tile_count();
        let _span = tracing::debug_span!(
            "mext.reduce_cycles.hull.project",
            packed_projection_jobs = projects * tiles,
            products = projects * (64 + if tiles == 1 { 0 } else { 64 * tiles }),
        )
        .entered();
        let baseline = prefix
            .project(|i| own.pattern[i])
            .map_err(SumcheckError::backend)?;
        let baseline = dot_phi(phi, &baseline);
        let values = rows[start..start + own.retained_rows]
            .par_chunks_exact(width)
            .map(|record| {
                let projected = prefix.project(|i| record[i][self.word] ^ own.pattern[i])?;
                Ok(dot_phi(phi, &projected))
            })
            .collect::<Result<Vec<_>, PointsError>>()
            .map_err(SumcheckError::backend)?;
        let index = own.start >> slot_bits;
        let boxes = if baseline.is_zero() {
            Vec::new()
        } else {
            let full_mask = (1 << (self.log_t - slot_bits)) - 1;
            let free_mask = (1 << (own.log_rows - slot_bits)) - 1;
            vec![ConstantCube {
                fixed: full_mask ^ free_mask,
                vertex: index,
                value: baseline,
            }]
        };
        Ok(BankState::Materialized {
            intervals: vec![ZeroInterval {
                start: index,
                values,
            }],
            boxes,
            weight: EqualityWeight::new(rect, slot_bits, point, self.log_t),
        })
    }
}
