use binary_jolt_arith::BitLinearMap;
use jolt_field::F128;
use rayon::prelude::*;

use super::cycles::CycleArithmetic;
use super::{Plan, TILE, ZERO};
use crate::source::CycleSource;

pub(super) struct DeferredTail {
    pub(super) start: usize,
    pub(super) words: Vec<F128>,
    pub(super) shapes: Vec<F128>,
}

/// Probes backwards from the final cycle then runs one parallel verification
/// pass to locate the longest verified suffix where every participating trace
/// word, bytecode row, and digit column repeats.
pub(super) fn detect_deferred_tail<S: CycleSource>(
    source: &S,
    plan: &Plan,
    arithmetic: &CycleArithmetic,
    lift: &BitLinearMap<F128>,
    rows: &[Vec<F128>],
) -> Option<DeferredTail> {
    let cycles = source.cycles();
    if cycles < 128 {
        return None;
    }
    let last = cycles - 1;
    let last_row = source.bytecode_index(last);
    let last_words: Vec<u64> = plan
        .trace
        .iter()
        .map(|w| source.trace_word(w.word, last))
        .collect();
    let cols = arithmetic.columns;
    let last_digits: Vec<u16> = (0..cols)
        .map(|c| source.digit(c, last).map_or(0, |d| (d + 1) as u16))
        .collect();

    let matches_one = |cycle: usize| {
        if source.bytecode_index(cycle) != last_row {
            return false;
        }
        for (w, &expected) in plan.trace.iter().zip(&last_words) {
            if source.trace_word(w.word, cycle) != expected {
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
        return None;
    }

    let scan_chunk = |start: usize, end: usize| -> Option<usize> {
        const BLOCK: usize = 256;
        let mut raw = [0_u64; BLOCK];
        let mut digits = if cols != 0 {
            vec![0_u16; BLOCK * cols]
        } else {
            Vec::new()
        };
        let mut blk_end = end;
        while blk_end > start {
            let blk_start = blk_end.saturating_sub(BLOCK).max(start);
            let len = blk_end - blk_start;
            let mut mismatch = false;
            for cycle in blk_start..blk_end {
                if source.bytecode_index(cycle) != last_row {
                    mismatch = true;
                    break;
                }
            }
            if !mismatch {
                for (w, &expected) in plan.trace.iter().zip(&last_words) {
                    source.trace_word_block(w.word, blk_start, &mut raw[..len]);
                    if raw[..len].iter().any(|&v| v != expected) {
                        mismatch = true;
                        break;
                    }
                }
            }
            if !mismatch && cols != 0 {
                let dslice = &mut digits[..len * cols];
                if cols == source.digit_columns() {
                    source.digits(blk_start..blk_end, dslice);
                } else {
                    source.digits_prefix(blk_start..blk_end, cols, dslice);
                }
                if dslice
                    .chunks_exact(cols)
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
        return None;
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
        return None;
    }
    let mut digits = vec![0_u16; cols];
    let mut words = vec![[ZERO; TILE]; plan.trace.len()];
    let mut values = vec![[ZERO; TILE]; plan.shapes.len()];
    arithmetic.trace(plan, source, lift, last, 1, &mut digits, &mut words);
    arithmetic.shapes(plan, source, rows, last, 1, &digits, &words, &mut values);
    Some(DeferredTail {
        start,
        words: words.iter().map(|slot| slot[0]).collect(),
        shapes: values.iter().map(|slot| slot[0]).collect(),
    })
}
