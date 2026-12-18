//! On-demand per-selector cycle bucket arena and constant-tail detection for `fold_pass`.

use super::{BucketPlacement, FoldLayout, ZERO};
use crate::source::CycleSource;
use jolt_field::F128;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut, Range};
use std::sync::Mutex;

const INITIAL_ARENA_CAP: usize = 32_768;

#[inline(always)]
fn encode_offset(offset: usize) -> Option<NonZeroUsize> {
    offset.checked_add(1).and_then(NonZeroUsize::new)
}

#[inline(always)]
fn decode_offset(encoded: Option<NonZeroUsize>) -> Option<usize> {
    encoded.map(|n| n.get() - 1)
}

#[derive(Clone, Copy)]
pub(super) struct SlotMeta {
    pub(super) slot_len: usize,
    pub(super) words_len: usize,
    pub(super) is_bytes: bool,
}

/// Static per-selector sizing metadata shared across workers in `CyclePass`.
pub(super) struct ArenaLayout {
    pub(super) shape_slot_bases: Vec<usize>,
    pub(super) slot_lens: Vec<usize>,
    pub(super) slot_meta: Vec<SlotMeta>,
    pub(super) total_slots: usize,
    pub(super) max_data_entries: usize,
    pub(super) hist_len: usize,
    pub(super) layout_entries: usize,
    pub(super) row_len: usize,
}

impl ArenaLayout {
    pub(super) fn new(layout: &FoldLayout, cycle_entries: usize, row_len: usize) -> Self {
        let mut shape_slot_bases = Vec::with_capacity(layout.shapes.len());
        let mut total_slots = 0;
        for sl in &layout.shapes {
            shape_slot_bases.push(total_slots);
            total_slots += sl.bases.len();
        }
        let mut slot_lens = Vec::with_capacity(total_slots);
        let mut slot_meta = Vec::with_capacity(total_slots);
        let mut max_data_entries = 0_usize;
        for sl in &layout.shapes {
            let meta = sl.meta_len();
            // Always reserve one trailing F128 for the selector slot's total
            // weight so `bucket_word` can skip zero words and zero bytes/nibbles.
            let has_total = 1_usize;
            for h in 0..sl.bases.len() {
                let is_bytes = sl.bytes(h);
                let size = BucketPlacement::from_bytes(is_bytes).word_entries();
                let words_len = sl.words.len() * size;
                let len = words_len + meta + has_total;
                slot_lens.push(len);
                slot_meta.push(SlotMeta {
                    slot_len: len,
                    words_len,
                    is_bytes,
                });
                max_data_entries += len;
            }
        }
        let hist_len = cycle_entries.saturating_sub(layout.entries);
        Self {
            shape_slot_bases,
            slot_lens,
            slot_meta,
            total_slots,
            max_data_entries,
            hist_len,
            layout_entries: layout.entries,
            row_len,
        }
    }

    #[inline(always)]
    pub(super) fn flat_slot(&self, shape: usize, compact_h: usize) -> usize {
        self.shape_slot_bases[shape] + compact_h
    }
}

/// Per-worker bucket storage that allocates selector slots lazily on first hit.
pub(super) struct CycleArena {
    pub(super) slot_offsets: Vec<Option<NonZeroUsize>>,
    pub(super) data: Vec<F128>,
    pub(super) hist: Vec<F128>,
    pub(super) rows: Vec<F128>,
    max_data_entries: usize,
}

impl CycleArena {
    pub(super) fn new(layout: &ArenaLayout) -> Self {
        let rows = if layout.row_len != 0 {
            unsafe_allocate_zero_vec(layout.row_len)
        } else {
            Vec::new()
        };
        Self {
            slot_offsets: vec![None; layout.total_slots],
            data: Vec::with_capacity(layout.max_data_entries.min(INITIAL_ARENA_CAP)),
            hist: vec![ZERO; layout.hist_len],
            rows,
            max_data_entries: layout.max_data_entries,
        }
    }

    #[inline(always)]
    fn slot_range(&self, flat: usize, slot_len: usize) -> Option<Range<usize>> {
        let start = decode_offset(self.slot_offsets[flat])?;
        Some(start..start + slot_len)
    }

    #[inline(always)]
    pub(super) fn slot_mut(&mut self, flat: usize, slot_len: usize) -> &mut [F128] {
        if let Some(range) = self.slot_range(flat, slot_len) {
            &mut self.data[range]
        } else {
            self.alloc_slot(flat, slot_len)
        }
    }

    #[cold]
    fn alloc_slot(&mut self, flat: usize, slot_len: usize) -> &mut [F128] {
        let o = self.data.len();
        let needed = o + slot_len;
        if needed > self.data.capacity() {
            let target = self
                .data
                .capacity()
                .saturating_mul(2)
                .max(needed)
                .min(self.max_data_entries);
            self.data.reserve_exact(target - self.data.len());
        }
        self.data.resize(needed, ZERO);
        debug_assert!(o < usize::MAX);
        self.slot_offsets[flat] = encode_offset(o);
        &mut self.data[o..needed]
    }

    #[inline(always)]
    pub(super) fn slot(&self, flat: usize, slot_len: usize) -> Option<&[F128]> {
        let range = self.slot_range(flat, slot_len)?;
        Some(&self.data[range])
    }

    #[inline(always)]
    pub(super) fn slot_and_hist_mut(
        &mut self,
        flat: usize,
        slot_len: usize,
    ) -> Option<(&[F128], &mut [F128])> {
        let range = self.slot_range(flat, slot_len)?;
        Some((&self.data[range], &mut self.hist))
    }
}

/// Bounded worker pool of `CycleArena`s (at most one arena per Rayon worker).
pub(super) struct ArenaPool<'a> {
    layout: &'a ArenaLayout,
    free: Mutex<Vec<CycleArena>>,
}

pub(super) struct ArenaGuard<'a> {
    pool: &'a ArenaPool<'a>,
    arena: Option<CycleArena>,
}

impl Deref for ArenaGuard<'_> {
    type Target = CycleArena;
    #[inline(always)]
    fn deref(&self) -> &CycleArena {
        self.arena.as_ref().unwrap_or_else(|| unreachable!())
    }
}

impl DerefMut for ArenaGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut CycleArena {
        self.arena.as_mut().unwrap_or_else(|| unreachable!())
    }
}

impl Drop for ArenaGuard<'_> {
    fn drop(&mut self) {
        if let Some(arena) = self.arena.take() {
            if let Ok(mut free) = self.pool.free.lock() {
                free.push(arena);
            }
        }
    }
}

impl<'a> ArenaPool<'a> {
    pub(super) fn new(layout: &'a ArenaLayout) -> Self {
        Self {
            layout,
            free: Mutex::new(Vec::with_capacity(rayon::current_num_threads())),
        }
    }

    pub(super) fn take(&self) -> ArenaGuard<'_> {
        let arena = self
            .free
            .lock()
            .ok()
            .and_then(|mut free| free.pop())
            .unwrap_or_else(|| CycleArena::new(self.layout));
        ArenaGuard {
            pool: self,
            arena: Some(arena),
        }
    }

    /// Merges all worker arenas into one by XORing only observed selector slots.
    pub(super) fn merge(self) -> CycleArena {
        let mut arenas = self.free.into_inner().unwrap_or_default();
        if arenas.is_empty() {
            return CycleArena::new(self.layout);
        }
        if arenas.len() == 1 {
            return arenas.swap_remove(0);
        }
        let mut dst = arenas.swap_remove(0);
        // Ensure dst has every touched slot allocated before parallel XOR merge.
        let mut touched_slots: Vec<(usize, usize, usize)> = Vec::new();
        for src in &arenas {
            for (d, &s) in dst.hist.iter_mut().zip(&src.hist) {
                *d += s;
            }
            for (flat, &off) in src.slot_offsets.iter().enumerate() {
                if off.is_some() && dst.slot_offsets[flat].is_none() {
                    let len = self.layout.slot_lens[flat];
                    let _ = dst.slot_mut(flat, len);
                }
            }
        }
        for (flat, &off) in dst.slot_offsets.iter().enumerate() {
            if let Some(start) = decode_offset(off) {
                let len = self.layout.slot_lens[flat];
                if len != 0 {
                    touched_slots.push((flat, start, len));
                }
            }
        }
        if touched_slots.len() >= 8 && arenas.len() >= 2 {
            touched_slots.sort_unstable_by_key(|&(_, off, _)| off);
            let mut slices: Vec<(usize, &mut [F128])> = Vec::with_capacity(touched_slots.len());
            let mut rest = dst.data.as_mut_slice();
            let mut cursor = 0;
            for &(flat, off, len) in &touched_slots {
                let (_, after) = rest.split_at_mut(off - cursor);
                let (slot, next) = after.split_at_mut(len);
                slices.push((flat, slot));
                rest = next;
                cursor = off + len;
            }
            slices.into_par_iter().for_each(|(flat, d)| {
                for src in &arenas {
                    if let Some(start) = decode_offset(src.slot_offsets[flat]) {
                        let s = &src.data[start..start + d.len()];
                        for (left, &right) in d.iter_mut().zip(s) {
                            *left += right;
                        }
                    }
                }
            });
        } else {
            for &(flat, dst_off, len) in &touched_slots {
                let d = &mut dst.data[dst_off..dst_off + len];
                for src in &arenas {
                    if let Some(start) = decode_offset(src.slot_offsets[flat]) {
                        let s = &src.data[start..start + len];
                        for (left, &right) in d.iter_mut().zip(s) {
                            *left += right;
                        }
                    }
                }
            }
        }
        if !dst.rows.is_empty() && !arenas.is_empty() {
            if dst.rows.len() <= 4096 {
                for src in &arenas {
                    for (left, &right) in dst.rows.iter_mut().zip(&src.rows) {
                        *left += right;
                    }
                }
            } else {
                dst.rows
                    .par_chunks_mut(4096)
                    .enumerate()
                    .for_each(|(chunk, out)| {
                        let start = chunk * 4096;
                        let end = start + out.len();
                        for src in &arenas {
                            for (left, &right) in out.iter_mut().zip(&src.rows[start..end]) {
                                *left += right;
                            }
                        }
                    });
            }
        }
        dst
    }
}

/// Scans backwards in parallel exponential windows to find the start of a
/// verified constant suffix across all trace words, bytecode indices (if any),
/// and `0..columns` digit columns read by `CyclePass`.
pub(super) fn detect_fold_tail<S: CycleSource>(
    source: &S,
    trace_words: &[usize],
    columns: usize,
    check_bytecode: bool,
) -> usize {
    let cycles = source.cycles();
    if cycles < 128 {
        return cycles;
    }
    let last = cycles - 1;
    let last_row = if check_bytecode {
        source.bytecode_index(last)
    } else {
        0
    };
    let last_words: Vec<u64> = trace_words
        .iter()
        .map(|&w| source.trace_word(w, last))
        .collect();
    let last_digits: Vec<u16> = (0..columns)
        .map(|c| source.digit(c, last).map_or(0, |d| (d + 1) as u16))
        .collect();

    let matches_one = |cycle: usize| {
        if check_bytecode && source.bytecode_index(cycle) != last_row {
            return false;
        }
        for (&w, &expected) in trace_words.iter().zip(&last_words) {
            if source.trace_word(w, cycle) != expected {
                return false;
            }
        }
        for (c, &expected) in last_digits.iter().enumerate() {
            let actual = source.digit(c, cycle).map_or(0, |d| (d + 1) as u16);
            if actual != expected {
                return false;
            }
        }
        true
    };
    if !matches_one(last - 1) {
        return cycles;
    }

    let scan_chunk = |start: usize, end: usize| -> Option<usize> {
        const BLOCK: usize = 64;
        const STACK_COLS: usize = 16;
        let mut raw = [0_u64; BLOCK];
        let mut stack_digits = [0_u16; BLOCK * STACK_COLS];
        let mut heap_digits = if columns > STACK_COLS {
            vec![0_u16; BLOCK * columns]
        } else {
            Vec::new()
        };
        let mut blk_end = end;
        while blk_end > start {
            let blk_start = blk_end.saturating_sub(BLOCK).max(start);
            let len = blk_end - blk_start;
            let mut mismatch = false;
            if check_bytecode {
                for cycle in blk_start..blk_end {
                    if source.bytecode_index(cycle) != last_row {
                        mismatch = true;
                        break;
                    }
                }
            }
            if !mismatch {
                for (&w, &expected) in trace_words.iter().zip(&last_words) {
                    source.trace_word_block(w, blk_start, &mut raw[..len]);
                    if raw[..len].iter().any(|&v| v != expected) {
                        mismatch = true;
                        break;
                    }
                }
            }
            if !mismatch && columns != 0 {
                let dslice = if columns <= STACK_COLS {
                    &mut stack_digits[..len * columns]
                } else {
                    &mut heap_digits[..len * columns]
                };
                if columns == source.digit_columns() {
                    source.digits(blk_start..blk_end, dslice);
                } else {
                    source.digits_prefix(blk_start..blk_end, columns, dslice);
                }
                if dslice
                    .chunks_exact(columns)
                    .any(|row| row != last_digits.as_slice())
                {
                    mismatch = true;
                }
            }
            if mismatch {
                let mut pos = blk_end;
                while pos > blk_start && matches_one(pos - 1) {
                    pos -= 1;
                }
                return Some(pos);
            }
            blk_end = blk_start;
        }
        None
    };

    let mut step = 1_usize;
    let mut lo = 0_usize;
    let mut hi = last - 1;
    while step < last {
        let probe = last - 1 - step;
        if !matches_one(probe) {
            lo = probe;
            break;
        }
        hi = probe;
        step <<= 1;
    }
    let guess = if !matches_one(lo) {
        let mut l = lo;
        let mut r = hi;
        while l + 1 < r {
            let mid = l + (r - l) / 2;
            if matches_one(mid) {
                r = mid;
            } else {
                l = mid;
            }
        }
        r
    } else {
        0
    };
    if cycles - guess < 64 {
        return cycles;
    }

    const CHUNK: usize = 8192;
    let span = last - guess;
    let chunk_count = span.div_ceil(CHUNK);
    let found = if chunk_count <= 1 {
        scan_chunk(guess, last)
    } else {
        (0..chunk_count)
            .into_par_iter()
            .map(|i| {
                let cs = guess + i * CHUNK;
                let ce = (cs + CHUNK).min(last);
                scan_chunk(cs, ce)
            })
            .reduce(|| None, Ord::max)
    };
    let start = found.unwrap_or(guess);
    if cycles - start < 64 {
        cycles
    } else {
        start
    }
}

/// Computes `Σ_{j = tail_start}^{cycles - 1} high[j / low.len()] * low[j % low.len()]`
/// in `O(low.len() + high.len())` additions.
pub(super) fn tail_eq_weight(low: &[F128], high: &[F128], tail_start: usize) -> F128 {
    let low_len = low.len();
    let first_block = tail_start / low_len;
    let partial_off = tail_start % low_len;
    let mut weight = ZERO;
    let full_start = if partial_off != 0 {
        let rem: F128 = low[partial_off..].iter().copied().sum();
        weight += high[first_block] * rem;
        first_block + 1
    } else {
        first_block
    };
    if full_start < high.len() {
        let low_sum: F128 = low.iter().copied().sum();
        let high_sum: F128 = high[full_start..].iter().copied().sum();
        weight += high_sum * low_sum;
    }
    weight
}

#[cfg(test)]
mod tests {
    use super::{decode_offset, encode_offset, CycleArena};

    // keep: (b) arena slot offsets must round-trip losslessly across the u32::MAX boundary without colliding with unallocated
    #[test]
    fn arena_slot_offsets_preserve_values_past_u32_max() {
        let mut arena = CycleArena {
            slot_offsets: vec![None; 6],
            data: Vec::new(),
            hist: Vec::new(),
            rows: Vec::new(),
            max_data_entries: 0,
        };
        assert_eq!(arena.slot_range(0, 16), None);
        assert_eq!(decode_offset(None), None);
        let boundary_offsets: &[usize] = {
            #[cfg(target_pointer_width = "64")]
            {
                &[
                    0,
                    u32::MAX as usize - 1,
                    u32::MAX as usize,
                    u32::MAX as usize + 1,
                    4_295_091_815,
                ]
            }
            #[cfg(not(target_pointer_width = "64"))]
            {
                &[0, 1, 1024, (isize::MAX as usize) / 16 - 163_841]
            }
        };
        let slot_len = 163_841;
        for (flat, &offset) in boundary_offsets.iter().enumerate() {
            let encoded = encode_offset(offset);
            assert!(encoded.is_some());
            assert_eq!(decode_offset(encoded), Some(offset));
            arena.slot_offsets[flat + 1] = encoded;
            assert_eq!(
                arena.slot_range(flat + 1, slot_len),
                Some(offset..offset + slot_len)
            );
        }
        assert_eq!(arena.slot_range(0, slot_len), None);
    }
}
