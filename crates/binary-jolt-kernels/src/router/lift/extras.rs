//! Delayed streaming and `eq`-prefix materialization for deferred attachment extras.

use super::cycles::lift_words;
use super::deferred::{CycleLiftScratch, DeferredCycleLift, DeferredTiles};
use super::{chunk_views, TileWords, WordTile, TILE, ZERO};
use crate::round::eq::eq_table;
use crate::source::CycleSource;
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Evaluates `Σ_i vals[i] * eq[i]` into `acc`, collapsing constant/zero tiles
/// and using a branchless 4-way unrolled dual-accumulator loop otherwise.
#[inline(always)]
fn dot_tile_eq(vals: &[F128], eq: &[F128], eq_sum: F128, acc: &mut F128Accumulator) {
    let len = vals.len();
    if len == 0 {
        return;
    }
    let first = vals[0];
    if vals[len - 1] == first && vals[len >> 1] == first && vals[1..] == vals[..len - 1] {
        if first != ZERO {
            acc.fmadd(first, eq_sum);
        }
        return;
    }
    let mut a1 = F128Accumulator::default();
    let (v_chunks, v_rem) = vals.as_chunks::<4>();
    let (e_chunks, e_rem) = eq.as_chunks::<4>();
    for (vc, ec) in v_chunks.iter().zip(e_chunks) {
        acc.fmadd(vc[0], ec[0]);
        a1.fmadd(vc[1], ec[1]);
        acc.fmadd(vc[2], ec[2]);
        a1.fmadd(vc[3], ec[3]);
    }
    for (&v, &e) in v_rem.iter().zip(e_rem) {
        acc.fmadd(v, e);
    }
    acc.merge(a1);
}

/// Evaluates `Σ_i vals[i] * eq[i]` for a small slice (`len <= TILE`),
/// collapsing constant/zero tiles and using branchless 4-way unrolled `fmadd` otherwise.
#[inline(always)]
fn dot_slice_eq(vals: &[F128], eq: &[F128], eq_sum: F128) -> F128 {
    let len = vals.len();
    if len == 0 {
        return ZERO;
    }
    let first = vals[0];
    if vals[len - 1] == first && vals[len >> 1] == first && vals[1..] == vals[..len - 1] {
        return if first == ZERO || eq_sum == F128::from_raw(1) {
            first
        } else {
            first * eq_sum
        };
    }
    let mut a0 = F128Accumulator::default();
    let mut a1 = F128Accumulator::default();
    let (v_chunks, v_rem) = vals.as_chunks::<4>();
    let (e_chunks, e_rem) = eq.as_chunks::<4>();
    for (vc, ec) in v_chunks.iter().zip(e_chunks) {
        a0.fmadd(vc[0], ec[0]);
        a1.fmadd(vc[1], ec[1]);
        a0.fmadd(vc[2], ec[2]);
        a1.fmadd(vc[3], ec[3]);
    }
    for (&v, &e) in v_rem.iter().zip(e_rem) {
        a0.fmadd(v, e);
    }
    a0.merge(a1);
    a0.reduce()
}

fn set_bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(bit)
    })
}

// Wide banks pass one index through the tile selector. Only the first call
// loads the shared words. A scratch bank index always fits in 63 bits.
const REUSE_WORDS: u64 = 1 << 63;

pub(super) trait ExtrasLiftTiles: Send + Sync {
    /// Evaluates active extras for `len` bound rows starting at `start` (`len * block <= TILE`),
    /// writing `scratch.extras[extra][..len]`.
    fn fill_extras_tile(
        &self,
        start: usize,
        len: usize,
        eq_prefix: &[F128],
        eq_sum: F128,
        selector: u64,
        scratch: &mut CycleLiftScratch,
    );

    /// Evaluates active extras for one bound pair (`rows = [2*pair, 2*pair + 1]`) when
    /// `block = eq_prefix.len() >= TILE`, writing `scratch.extras[extra][0..2]`.
    fn fill_extras_pair(
        &self,
        pair: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        extra_mask: u64,
        scratch: &mut CycleLiftScratch,
    );

    /// Evaluates all extras for `outputs[extra][..rows]` starting at bound row `start_row`
    /// when `block = eq_prefix.len()`.
    fn materialize_extras_chunk(
        &self,
        start_row: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
    );
}

impl<S, C> DeferredTiles<S, C>
where
    S: CycleSource,
    C: Fn(usize, usize, &BitLinearMap<F128>, WordTile<'_>, &mut [F128]) + Send + Sync,
{
    fn dense_words<'a>(
        &self,
        start: usize,
        count: usize,
        words: &'a mut [[F128; TILE]],
    ) -> WordTile<'a> {
        if let Some(tail) = self.tail.as_ref().filter(|tail| start >= tail.start) {
            for (&value, slot) in tail.words.iter().zip(&mut *words) {
                slot[..count].fill(value);
            }
        } else {
            let mut raw = [0; TILE];
            for (plan, slot) in self.plan.trace.iter().zip(&mut *words) {
                self.source
                    .trace_word_block(plan.word, start, &mut raw[..count]);
                lift_words(&self.base_lifts, &raw[..count], slot);
            }
        }
        WordTile::ready(words, count)
    }

    // An attachment may read only one native word, or none at all. Other
    // callbacks for the same tile share initialized slots, including wide banks.
    pub(super) fn extra_words<'a>(
        &'a self,
        start: usize,
        count: usize,
        slots: &'a mut [OnceLock<[F128; TILE]>],
        reuse: bool,
    ) -> WordTile<'a> {
        if !reuse {
            for slot in &mut *slots {
                let _ = slot.take();
            }
        }
        WordTile {
            words: TileWords::Lazy {
                slots,
                source: &*self.source,
                trace: &self.plan.trace,
                lifts: &self.base_lifts,
                start,
            },
            count,
        }
    }
}

impl<S, C> ExtrasLiftTiles for DeferredTiles<S, C>
where
    S: CycleSource,
    C: Fn(usize, usize, &BitLinearMap<F128>, WordTile<'_>, &mut [F128]) + Send + Sync,
{
    fn fill_extras_tile(
        &self,
        start: usize,
        len: usize,
        eq_prefix: &[F128],
        eq_sum: F128,
        selector: u64,
        scratch: &mut CycleLiftScratch,
    ) {
        let block = eq_prefix.len();
        let count = len * block;
        debug_assert!(count <= TILE);
        let cycle = start * block;
        let wide = self.extra_count > 64;
        let words = self.extra_words(
            cycle,
            count,
            &mut scratch.lazy,
            wide && selector & REUSE_WORDS != 0,
        );
        let mut raw = [ZERO; TILE];
        let mut fill = |extra: usize| {
            let output = &mut scratch.extras[extra];
            (self.callback)(extra, cycle, &self.lift, words, &mut raw[..count]);
            for (row, chunk) in raw[..count].chunks_exact(block).enumerate() {
                output[row] = dot_slice_eq(chunk, eq_prefix, eq_sum);
            }
        };
        if wide {
            fill((selector & !REUSE_WORDS) as usize);
        } else {
            for extra in set_bits(selector) {
                fill(extra);
            }
        }
    }

    fn fill_extras_pair(
        &self,
        pair: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        extra_mask: u64,
        scratch: &mut CycleLiftScratch,
    ) {
        let block = eq_prefix.len();
        debug_assert!(block >= TILE && block.is_multiple_of(TILE));
        let sub_tiles = block / TILE;
        let mut raw = [ZERO; TILE];
        debug_assert!(self.extra_count <= 64);
        let mut accs = [[F128Accumulator::default(); 2]; 64];
        for side in 0..2 {
            let row_cycle = (2 * pair + side) * block;
            for sub in 0..sub_tiles {
                let cycle = row_cycle + sub * TILE;
                let words = self.extra_words(cycle, TILE, &mut scratch.lazy, false);
                let eq_slice = &eq_prefix[sub * TILE..(sub + 1) * TILE];
                let eq_sum = eq_tile_sums[sub];
                for (extra, acc) in set_bits(extra_mask).zip(&mut accs) {
                    (self.callback)(extra, cycle, &self.lift, words, &mut raw);
                    dot_tile_eq(&raw, eq_slice, eq_sum, &mut acc[side]);
                }
            }
        }
        for (extra, acc) in set_bits(extra_mask).zip(&accs) {
            scratch.extras[extra][0] = acc[0].reduce();
            scratch.extras[extra][1] = acc[1].reduce();
        }
    }

    fn materialize_extras_chunk(
        &self,
        start_row: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
    ) {
        let block = eq_prefix.len();
        let rows = outputs[0].len();
        let mut raw = [ZERO; TILE];
        if let Ok(eq) = <&[F128; TILE]>::try_from(eq_prefix) {
            for offset in 0..rows {
                let cycle = (start_row + offset) * TILE;
                let words = self.dense_words(cycle, TILE, &mut scratch.words);
                for (extra, out) in outputs.iter_mut().enumerate() {
                    (self.callback)(extra, cycle, &self.lift, words, &mut raw);
                    out[offset] = dot_slice_eq(&raw, eq, eq_tile_sums[0]);
                }
            }
            return;
        }
        if block < TILE {
            let eq_sum = eq_tile_sums[0];
            let step = TILE / block;
            for offset in (0..rows).step_by(step) {
                let len = step.min(rows - offset);
                let count = len * block;
                let cycle = (start_row + offset) * block;
                let words = self.dense_words(cycle, count, &mut scratch.words);
                for (extra, out) in outputs.iter_mut().enumerate() {
                    (self.callback)(extra, cycle, &self.lift, words, &mut raw[..count]);
                    for (r, chunk) in raw[..count].chunks_exact(block).enumerate() {
                        out[offset + r] = dot_slice_eq(chunk, eq_prefix, eq_sum);
                    }
                }
            }
            return;
        }
        debug_assert!(block.is_multiple_of(TILE));
        let sub_tiles = block / TILE;
        let mut accs = vec![F128Accumulator::default(); self.extra_count];
        for r in 0..rows {
            for acc in &mut accs {
                *acc = F128Accumulator::default();
            }
            let row_cycle = (start_row + r) * block;
            for sub in 0..sub_tiles {
                let cycle = row_cycle + sub * TILE;
                let words = self.dense_words(cycle, TILE, &mut scratch.words);
                let eq_slice = &eq_prefix[sub * TILE..(sub + 1) * TILE];
                let eq_sum = eq_tile_sums[sub];
                for (extra, acc) in accs.iter_mut().enumerate() {
                    (self.callback)(extra, cycle, &self.lift, words, &mut raw);
                    dot_tile_eq(&raw, eq_slice, eq_sum, acc);
                }
            }
            for (out, acc) in outputs.iter_mut().zip(&accs) {
                out[r] = acc.reduce();
            }
        }
    }
}

/// Precomputed `eq(bound, ·)` tables for evaluating deferred extras after native shapes materialize.
pub(crate) struct DeferredExtras {
    lift: DeferredCycleLift,
    bound: Vec<F128>,
    eq_prefix: Vec<F128>,
    eq_tile_sums: Vec<F128>,
}

impl DeferredExtras {
    pub(crate) fn new(lift: DeferredCycleLift, bound: Vec<F128>) -> Self {
        let (eq_prefix, eq_tile_sums) = build_eq_prefix(&bound);
        Self {
            lift,
            bound,
            eq_prefix,
            eq_tile_sums,
        }
    }

    pub(crate) fn bound_len(&self) -> usize {
        self.bound.len()
    }

    pub(crate) fn block(&self) -> usize {
        self.eq_prefix.len()
    }

    pub(crate) fn bind(&mut self, challenge: F128) {
        self.bound.push(challenge);
        let (eq_prefix, eq_tile_sums) = build_eq_prefix(&self.bound);
        self.eq_prefix = eq_prefix;
        self.eq_tile_sums = eq_tile_sums;
    }

    pub(crate) fn scratch(&self) -> CycleLiftScratch {
        self.lift.scratch()
    }

    #[inline]
    pub(crate) fn fill_tile(
        &self,
        start: usize,
        len: usize,
        extra_mask: u64,
        scratch: &mut CycleLiftScratch,
    ) {
        self.lift.fill_extras_tile(
            start,
            len,
            &self.eq_prefix,
            self.eq_tile_sums[0],
            extra_mask,
            scratch,
        );
    }

    #[inline]
    pub(crate) fn fill_pair(&self, pair: usize, extra_mask: u64, scratch: &mut CycleLiftScratch) {
        self.lift.fill_extras_pair(
            pair,
            &self.eq_prefix,
            &self.eq_tile_sums,
            extra_mask,
            scratch,
        );
    }

    pub(crate) fn fill_indices(
        &self,
        start: usize,
        len: usize,
        indices: &[usize],
        scratch: &mut CycleLiftScratch,
    ) {
        debug_assert!(self.lift.extras > 64);
        let fill = |row, rows, eq: &[F128], sum, scratch: &mut CycleLiftScratch| {
            for (i, &extra) in indices.iter().enumerate() {
                let selector = extra as u64 | if i == 0 { 0 } else { REUSE_WORDS };
                self.lift
                    .fill_extras_tile(row, rows, eq, sum, selector, scratch);
            }
        };
        if self.block() < TILE {
            fill(start, len, &self.eq_prefix, self.eq_tile_sums[0], scratch);
            return;
        }
        // Preserve cycle-major callback order when a row spans multiple tiles.
        let tiles = self.eq_tile_sums.len();
        let mut sums = vec![[ZERO; 2]; indices.len()];
        for side in 0..2 {
            for (sub, eq) in self.eq_prefix.as_chunks::<TILE>().0.iter().enumerate() {
                let row = (start + side) * tiles + sub;
                fill(row, 1, eq, self.eq_tile_sums[sub], scratch);
                for (&extra, sum) in indices.iter().zip(&mut sums) {
                    sum[side] += scratch.extras[extra][0];
                }
            }
        }
        for (&extra, sum) in indices.iter().zip(sums) {
            scratch.extras[extra][..2].copy_from_slice(&sum);
        }
    }

    /// Materializes all deferred extras at the current bound domain `cycles >> bound.len()`.
    pub(crate) fn materialize(self) -> Vec<Vec<F128>> {
        materialize_extras_with(&self.lift, &self.bound, &self.eq_prefix, &self.eq_tile_sums)
    }
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn materialize_extras_banks(lift: &DeferredCycleLift, bound: &[F128]) -> Vec<Vec<F128>> {
    let (eq_prefix, eq_tile_sums) = build_eq_prefix(bound);
    materialize_extras_with(lift, bound, &eq_prefix, &eq_tile_sums)
}

fn materialize_extras_with(
    lift: &DeferredCycleLift,
    bound: &[F128],
    eq_prefix: &[F128],
    eq_tile_sums: &[F128],
) -> Vec<Vec<F128>> {
    let len = lift.cycles >> bound.len();
    let total = lift.extras;
    if total == 0 {
        return Vec::new();
    }
    let mut banks: Vec<Vec<F128>> = (0..total).map(|_| unsafe_allocate_zero_vec(len)).collect();
    let threads = rayon::current_num_threads().max(1);
    let chunk = (len / (threads * 8)).clamp(64, 4096).min(len.max(1));
    let mut views = chunk_views(&mut banks, chunk);
    let chunks = len.div_ceil(chunk);
    views[..chunks * total]
        .par_chunks_mut(total)
        .enumerate()
        .for_each_init(
            || lift.scratch(),
            |scratch, (index, outputs)| {
                lift.materialize_extras_chunk(
                    index * chunk,
                    eq_prefix,
                    eq_tile_sums,
                    outputs,
                    scratch,
                );
            },
        );
    banks
}

pub(super) fn build_eq_prefix(bound: &[F128]) -> (Vec<F128>, Vec<F128>) {
    let eq_prefix = eq_table(bound, None);
    let eq_tile_sums = if eq_prefix.len() <= TILE {
        vec![eq_prefix.iter().copied().sum()]
    } else {
        eq_prefix
            .as_chunks::<TILE>()
            .0
            .iter()
            .map(|c| c.iter().copied().sum())
            .collect()
    };
    (eq_prefix, eq_tile_sums)
}

#[cfg(test)]
mod tests {
    use super::{dot_slice_eq, dot_tile_eq, ZERO};
    use jolt_field::{Accumulator, F128Accumulator, F128};

    // keep: (c) unrolled branchless dot_slice_eq and dot_tile_eq match naive dot product across zeros, constant runs, and distinct values
    #[test]
    fn unrolled_dot_matches_direct_sum() {
        let eq: Vec<F128> = (0..32)
            .map(|i| F128::from_raw((i as u128 + 1) * 0x10001 + 3))
            .collect();
        let eq_sum: F128 = eq.iter().copied().sum();
        let cases: Vec<Vec<F128>> = vec![
            vec![ZERO; 32],
            vec![F128::from_raw(0xabcd); 32],
            (0..32)
                .map(|i| {
                    if i < 8 {
                        ZERO
                    } else if i < 20 {
                        F128::from_raw(0x42)
                    } else if i < 28 {
                        ZERO
                    } else {
                        F128::from_raw((i as u128) * 17 + 1)
                    }
                })
                .collect(),
            (0..32)
                .map(|i| F128::from_raw((i as u128 + 1) * 0x9e37_79b9))
                .collect(),
        ];
        for vals in &cases {
            let expected: F128 = vals.iter().zip(&eq).fold(ZERO, |acc, (&v, &e)| acc + v * e);
            assert_eq!(dot_slice_eq(vals, &eq, eq_sum), expected);
            let mut acc = F128Accumulator::default();
            dot_tile_eq(vals, &eq, eq_sum, &mut acc);
            assert_eq!(acc.reduce(), expected);
        }
    }
}
