//! Sparse address folds for the protected-change term of RAM read checking.

use super::{bind_pair, zeroed, RamCore, RamError, RamOptions, ZERO};
use crate::memory::MemoryTrace;
use binary_jolt_arith::{word_mask::WordMask, BitLinearMap};
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

// A(k) = sum_j eq(r_cycle,j) Store(j) Inc(j) [addr_j=k]. Its product
// with the separately restricted mask supplies even the cached packed rounds.
pub(super) struct Protection {
    pub(super) mask: WordMask<F128>,
    pub(super) gamma: F128,
    rows: Vec<(u32, F128)>,
}
impl Protection {
    /// `rows` holds at most one row per word, sorted by address.
    pub(super) fn new(ranges: &[Range<u64>], gamma: F128, rows: Vec<(u32, F128)>) -> Self {
        Self {
            mask: WordMask::new(ranges),
            gamma,
            rows,
        }
    }

    pub(super) fn bind(&mut self, r: F128) {
        self.mask.bind_low(r);
        if self.rows.len() >= 16_384 {
            self.rows = bind_rows_parallel(&self.rows, r);
            return;
        }
        let mut written = 0;
        let mut read = 0;
        let total = self.rows.len();
        while read < total {
            let (address, value) = self.rows[read];
            let pair = address >> 1;
            let bound = if address & 1 == 0 {
                if read + 1 < total && self.rows[read + 1].0 == address + 1 {
                    let high = self.rows[read + 1].1;
                    read += 2;
                    bind_pair([value, high], r)
                } else {
                    read += 1;
                    value + r * value
                }
            } else {
                read += 1;
                r * value
            };
            self.rows[written] = (pair, bound);
            written += 1;
        }
        self.rows.truncate(written);
    }

    pub(super) fn message(&self, direct: bool) -> [F128; 3] {
        let sums = if self.rows.len() >= 8192 {
            self.rows
                .par_chunks(4096)
                .map(|rows| sum_protection_rows(&self.mask, rows, direct))
                .reduce(
                    || [F128Accumulator::default(); 3],
                    |mut left, right| {
                        for (left, right) in left.iter_mut().zip(right) {
                            left.merge(right);
                        }
                        left
                    },
                )
        } else {
            sum_protection_rows(&self.mask, &self.rows, direct)
        };
        sums.map(|sum| self.gamma * sum.reduce())
    }
}

fn sum_protection_rows(
    mask: &WordMask<F128>,
    rows: &[(u32, F128)],
    direct: bool,
) -> [F128Accumulator; 3] {
    let mut sums = [F128Accumulator::default(); 3];
    for &(address, value) in rows {
        if address & 1 == 0 {
            let own = mask.at_suffix(u64::from(address));
            sums[0].fmadd(value, own);
            if direct {
                sums[2].fmadd(value, own);
            }
        } else if direct {
            sums[2].fmadd(value, mask.at_suffix(u64::from(address)));
        }
        sums[1].fmadd(value, mask.at_suffix(u64::from(address ^ 1)));
    }
    sums
}

fn bind_rows_chunk(rows: &[(u32, F128)], r: F128) -> Vec<(u32, F128)> {
    let mut out = Vec::with_capacity(rows.len());
    let mut read = 0;
    let total = rows.len();
    while read < total {
        let (address, value) = rows[read];
        let pair = address >> 1;
        let bound = if address & 1 == 0 {
            if read + 1 < total && rows[read + 1].0 == address + 1 {
                let high = rows[read + 1].1;
                read += 2;
                bind_pair([value, high], r)
            } else {
                read += 1;
                value + r * value
            }
        } else {
            read += 1;
            r * value
        };
        out.push((pair, bound));
    }
    out
}

fn bind_rows_parallel(rows: &[(u32, F128)], r: F128) -> Vec<(u32, F128)> {
    let parts = (4 * rayon::current_num_threads()).max(1);
    let step = rows.len().div_ceil(parts).max(2);
    let mut cuts = Vec::with_capacity(parts + 1);
    cuts.push(0);
    let mut cursor = step;
    while cursor < rows.len() {
        let mut cut = cursor;
        if (rows[cut - 1].0 >> 1) == (rows[cut].0 >> 1) {
            cut += 1;
        }
        if cut < rows.len() {
            cuts.push(cut);
        }
        cursor = cut + step;
    }
    cuts.push(rows.len());
    let chunks: Vec<Vec<(u32, F128)>> = cuts
        .par_windows(2)
        .map(|range| bind_rows_chunk(&rows[range[0]..range[1]], r))
        .collect();
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = zeroed(total, (0, ZERO));
    let mut rest = out.as_mut_slice();
    let mut targets = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let (target, tail) = rest.split_at_mut(chunk.len());
        targets.push(target);
        rest = tail;
    }
    targets
        .into_par_iter()
        .zip(&chunks)
        .for_each(|(target, chunk)| target.copy_from_slice(chunk));
    out
}

impl RamCore {
    /// Adds the protected-change term to read values while retaining native RAM history.
    /// Ranges must be checked, disjoint word intervals within the RAM domain.
    pub fn new_with_protection(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        initial: &[(u64, u64)],
        lift: Arc<BitLinearMap<F128>>,
        r_cycle: &[F128],
        options: RamOptions,
        protection: (&[Range<u64>], F128),
    ) -> Result<Self, RamError> {
        Self::new_native(
            memory,
            inc,
            initial,
            lift,
            r_cycle,
            options,
            Some(protection),
            None,
        )
    }
}
